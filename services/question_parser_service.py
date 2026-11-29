from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from services.document_extraction_service import normalize_text

# Matches a candidate numbered question header at the start of a line.
# Supports:
#   1) Palindrome
#   2) Reverse a string
#   3. Find factorial
#   4.Check whether a number is prime
#   5 Find duplicate elements
#   10) Find the largest element
#   10. Find the smallest element
#   **1. Palindrome** / ### 1) Palindrome / Q1. Palindrome / Question 1: Palindrome
_HEADER_RE = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?:(?P<md_heading>#{1,6})[ \t]+)?"
    r"(?P<bold_open>\*\*)?"
    r"(?:(?P<q_prefix>Question|Problem|Q)[ \t]*)?"
    r"(?P<num>\d{1,4})"
    r"(?:(?P<delim>[\)\.\:\-])(?P<after_delim>[ \t]*)|(?P<space_delim>[ \t]+))"
    r"(?P<rest>.+?)\s*$",
    re.IGNORECASE,
)

# Section headers inside a question body that commonly introduce numbered subpoints.
_SUBLIST_CUE_RE = re.compile(
    r"^\s*(?:\*\*|#{1,6}\s*)?"
    r"(?:requirements?|steps?|constraints?|rules?|examples?|example\s*\d*|"
    r"notes?|hints?|instructions?|tasks?|conditions?|edge\s*cases?|"
    r"follow[\s-]*ups?|input(?:\s*format)?|output(?:\s*format)?|"
    r"sample\s+(?:input|output)|test\s*cases?|sub[\s-]*(?:questions?|tasks?|problems?)|"
    r"specifications?|objectives?|expected\s+behavior|bonus|approach|algorithm)"
    r"(?:\*\*)?\s*:\s*$",
    re.IGNORECASE,
)

# Common boilerplate introductory lines (e.g., from ChatGPT / Gemini).
_INTRO_BOILERPLATE_RE = re.compile(
    r"^\s*(?:sure!?|certainly!?|of course!?|here\s+(?:are|is)\b|"
    r"below\s+(?:are|is)\b|practice\s+these\b|these\s+questions\b|"
    r"the\s+following\s+(?:are|is)\b|let'?s\s+practice\b)",
    re.IGNORECASE,
)

# Common closing / sign-off paragraphs at the end of generated question lists.
_CLOSING_BOILERPLATE_RE = re.compile(
    r"^\s*(?:hope\s+these\b|i\s+hope\b|good\s+luck\b|happy\s+coding\b|"
    r"let\s+me\s+know\s+if\b|feel\s+free\s+to\b|would\s+you\s+like\b|"
    r"if\s+you(?:'d|\s+would)\s+like\b|want\s+me\s+to\b|"
    r"practice\s+these\s+regularly\b|keep\s+practicing\b)",
    re.IGNORECASE,
)

# Reject false positives for space-only numbering like "5 + 3 = 8", "10 ms", "2025 Python".
_SPACE_ONLY_INVALID_REST_RE = re.compile(
    r"^(?:[\d\+\-\*\/=<>]|(?:ms|sec|secs|seconds?|min|mins|minutes?|hours?|bytes?|kb|mb|gb)\b)",
    re.IGNORECASE,
)

_CODE_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")


@dataclass
class ParsedQuestion:
    index: int
    title: str
    description: str = ""
    raw_number: int | None = None
    needs_review: bool = False
    review_reason: str = ""


@dataclass
class ParseResult:
    questions: list[ParsedQuestion] = field(default_factory=list)
    suggested_group_name: str = "Imported Questions"
    intro_text: str = ""
    outro_text: str = ""
    unclassified_blocks: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Candidate:
    line_idx: int
    indent_len: int
    num: int
    style: str  # ")", ".", ":", "-", "space", "q"
    raw_rest: str
    has_q_prefix: bool
    has_md_heading: bool
    has_bold: bool


def _clean_markdown_wrapping(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("**") and cleaned.endswith("**") and len(cleaned) > 4:
        cleaned = cleaned[2:-2].strip()
    elif cleaned.endswith("**") and "**" not in cleaned[:-2]:
        cleaned = cleaned[:-2].strip()
    return cleaned


def _match_candidate(line: str, line_idx: int) -> _Candidate | None:
    m = _HEADER_RE.match(line)
    if not m:
        return None

    indent_len = len(m.group("indent").expandtabs(4))
    num = int(m.group("num"))
    delim = m.group("delim")
    space_delim = m.group("space_delim")
    q_prefix = bool(m.group("q_prefix"))
    md_heading = bool(m.group("md_heading"))
    bold_open = bool(m.group("bold_open"))
    rest = m.group("rest").strip()

    if not rest:
        return None

    if delim is not None:
        style = "q" if q_prefix else delim
        # Reject decimals like "3.14 is pi" or math like "1)+2" when no space follows delimiter.
        if delim in (".", ")") and not m.group("after_delim"):
            if not re.match(r"^[A-Za-z\*\"'\(]", rest):
                return None
        if delim == "-" and not m.group("after_delim"):
            return None
        if delim == ":" and not q_prefix:
            # Bare "1: something" without Q prefix is often a ratio/example; require letter start.
            if not re.match(r"^[A-Za-z\*]", rest):
                return None
    elif space_delim is not None:
        style = "q" if q_prefix else "space"
        # Space-only numbering like "5 Find duplicate elements":
        # Guard against years (e.g., "2025 ...") and numeric expressions ("5 + 3").
        if num == 0 or num > 500:
            return None
        if _SPACE_ONLY_INVALID_REST_RE.match(rest):
            return None
        if not re.match(r"^[A-Za-z\*]", rest):
            return None
    else:
        return None

    return _Candidate(
        line_idx=line_idx,
        indent_len=indent_len,
        num=num,
        style=style,
        raw_rest=rest,
        has_q_prefix=q_prefix,
        has_md_heading=md_heading,
        has_bold=bold_open,
    )


def _split_title_and_inline_description(raw_rest: str) -> tuple[str, str]:
    """Extract a clean title and optional inline description from a header line."""
    cleaned = _clean_markdown_wrapping(raw_rest)

    # Handle ChatGPT style: "**Palindrome**: Write a program..." or "Palindrome: Write a program..."
    bold_colon = re.match(r"^(?:\*\*)?([^:\n]{2,70})(?:\*\*)?\s*:\s+(.+)$", raw_rest.strip())
    if bold_colon:
        candidate_title = _clean_markdown_wrapping(bold_colon.group(1))
        candidate_desc = bold_colon.group(2).strip()
        # Only split when the prefix looks like a concise title and the suffix is substantive.
        word_count = len(candidate_title.split())
        if 1 <= word_count <= 8 and len(candidate_desc) >= 15 and not candidate_title.endswith("."):
            return candidate_title, candidate_desc

    return cleaned, ""


def _strip_closing_text(description: str) -> tuple[str, str]:
    """Detach obvious conversational sign-off paragraphs from the last question."""
    if not description.strip():
        return description, ""

    paragraphs = description.split("\n\n")
    outro_parts: list[str] = []

    while len(paragraphs) >= 1:
        tail = paragraphs[-1].strip()
        if tail and _CLOSING_BOILERPLATE_RE.match(tail) and len(tail) <= 240:
            outro_parts.insert(0, paragraphs.pop())
        else:
            break

    if not outro_parts:
        return description, ""

    return "\n\n".join(paragraphs).strip(), "\n\n".join(outro_parts).strip()


def _is_intro_boilerplate(block: str) -> bool:
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if not lines:
        return True
    # Short document title / heading (1 line, <= 80 chars, no question-like multi-sentence body)
    if len(lines) == 1 and len(lines[0]) <= 80:
        return True
    return all(
        _INTRO_BOILERPLATE_RE.match(ln) or len(ln) <= 80
        for ln in lines
    )


def suggest_group_name(
    document_title: str = "",
    intro_text: str = "",
    source_name: str = "",
) -> str:
    """Deterministically suggest a clean, editable group name without any AI API."""
    candidates: list[str] = []

    if document_title.strip():
        candidates.append(document_title.strip())

    if intro_text.strip():
        for line in intro_text.splitlines():
            clean = line.strip().lstrip("#").strip("* ").strip()
            if not clean:
                continue
            # Extract topic from "Here are 30 Python beginner coding questions"
            m_intro = re.search(
                r"(?:here\s+(?:are|is)\s+(?:\d+\s+)?)(.+?)(?:\s+(?:coding\s+)?(?:questions?|problems?|exercises?)\b.*)?$",
                clean,
                re.IGNORECASE,
            )
            if m_intro and _INTRO_BOILERPLATE_RE.match(clean):
                extracted = m_intro.group(1).strip(" .:-")
                if extracted:
                    candidates.append(extracted)
            elif len(clean) <= 80:
                candidates.append(clean)
            break

    if source_name.strip() and source_name.strip().lower() != "pasted text":
        stem = Path(source_name.strip()).stem
        stem = re.sub(r"[_\-]+", " ", stem).strip()
        if stem:
            candidates.append(stem)

    for raw in candidates:
        cleaned = _clean_group_candidate(raw)
        if cleaned:
            return cleaned

    return "Imported Questions"


def _clean_group_candidate(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw.strip().lstrip("#").strip("* ").strip(".:-"))
    if not text:
        return ""

    # Strip leading counts like "30 " or "Top 25 "
    text = re.sub(r"^(?:top\s+)?\d+\s+", "", text, flags=re.IGNORECASE).strip()

    # Friendly normalization for common practice titles
    lower = text.lower()
    if re.search(r"\bpython\b", lower) and re.search(
        r"\b(beginner|beginners|basic|basics|fundamentals|programming practice)\b", lower
    ):
        return "Python Basics"

    # Strip trailing generic filler words when something specific remains
    trimmed = re.sub(
        r"\s+(?:coding\s+)?(?:questions?|problems?|exercises?|for\s+beginners?)\s*$",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip(" .:-")
    if trimmed and len(trimmed) >= 3:
        text = trimmed

    # Title-case if all lowercase or all uppercase
    if text.islower() or text.isupper():
        text = text.title()

    if len(text) > 60:
        text = text[:60].rsplit(" ", 1)[0].strip()

    return text


def parse_questions(
    raw_text: str,
    *,
    document_title: str = "",
    source_name: str = "",
) -> ParseResult:
    """Parse coding questions from normalized text while preserving original order.

    Uses contextual sequence detection to avoid treating numbered sub-requirements
    or code blocks as separate questions.
    """
    text = normalize_text(raw_text)
    if not text:
        return ParseResult(
            questions=[],
            suggested_group_name=suggest_group_name(document_title, "", source_name),
            warnings=["Input text is empty."],
        )

    lines = text.split("\n")

    # Pass 1: Identify all candidate numbered lines outside fenced code blocks.
    candidates_by_line: dict[int, _Candidate] = {}
    in_code_fence = False
    for idx, line in enumerate(lines):
        if _CODE_FENCE_RE.match(line):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        cand = _match_candidate(line, idx)
        if cand is not None:
            candidates_by_line[idx] = cand

    if not candidates_by_line:
        suggested = suggest_group_name(document_title, text, source_name)
        return ParseResult(
            questions=[],
            suggested_group_name=suggested,
            unclassified_blocks=[text],
            warnings=[
                "No numbered coding questions could be detected. "
                "Check that questions use a supported numbering format (e.g. '1) Title', '1. Title', or '1 Title')."
            ],
        )

    # Determine the baseline indentation (minimum indent among candidates).
    min_indent = min(c.indent_len for c in candidates_by_line.values())

    # Pass 2: Filter candidates into actual top-level question headers vs subpoints.
    accepted: list[_Candidate] = []
    accepted_line_set: set[int] = set()

    in_sublist_section = False
    sublist_last_num: int | None = None
    main_style: str | None = None
    last_q_num: int | None = None
    saw_blank_since_sublist_item = False
    in_code_fence = False

    # Precompute ordered candidate list for lookahead checks.
    ordered_cands = [candidates_by_line[i] for i in sorted(candidates_by_line)]
    cand_pos_map = {c.line_idx: pos for pos, c in enumerate(ordered_cands)}

    def _has_later_outer_continuation(from_pos: int, target_num: int, target_style: str) -> bool:
        return any(
            future.num == target_num and future.style == target_style
            for future in ordered_cands[from_pos + 1 : from_pos + 20]
        )

    for idx, line in enumerate(lines):
        if _CODE_FENCE_RE.match(line):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue

        stripped = line.strip()
        if not stripped:
            if in_sublist_section:
                saw_blank_since_sublist_item = True
            continue

        # Detect sub-section cues inside an active question (e.g., "Requirements:", "Steps:")
        if accepted and _SUBLIST_CUE_RE.match(line):
            in_sublist_section = True
            sublist_last_num = None
            saw_blank_since_sublist_item = False
            continue

        cand = candidates_by_line.get(idx)
        if cand is None:
            continue

        # Deeply indented candidates relative to the document's baseline are subpoints.
        if cand.indent_len > min_indent + 1:
            continue

        if not accepted:
            accepted.append(cand)
            accepted_line_set.add(idx)
            main_style = cand.style
            last_q_num = cand.num
            in_sublist_section = False
            sublist_last_num = None
            continue

        assert last_q_num is not None
        assert main_style is not None
        pos = cand_pos_map[idx]

        # Check if we are inside an explicit sublist section (e.g. after "Requirements:")
        if in_sublist_section:
            continues_main_sequence = cand.num == last_q_num + 1
            matches_main_style = cand.style == main_style
            continues_sublist = sublist_last_num is not None and cand.num == sublist_last_num + 1
            later_outer_exists = _has_later_outer_continuation(pos, last_q_num + 1, main_style)

            # If this item continues a sublist AND a real outer continuation appears later
            # (e.g., double-spaced "1. Step A\n\n2. Step B" inside Q1 before "2. Real Q2"),
            # keep it as a subpoint.
            if continues_sublist and later_outer_exists:
                sublist_last_num = cand.num
                saw_blank_since_sublist_item = False
                continue

            # If the style differs from main_style and a main_style continuation appears later,
            # keep this line inside the current question's sublist.
            if not matches_main_style and later_outer_exists:
                sublist_last_num = cand.num
                saw_blank_since_sublist_item = False
                continue

            # Exit sublist section when a blank line separates it from the next outer question.
            if saw_blank_since_sublist_item and continues_main_sequence and (
                matches_main_style or cand.num > 1
            ):
                in_sublist_section = False
                sublist_last_num = None
                saw_blank_since_sublist_item = False
            else:
                # Keep as a subpoint inside the current question's description.
                sublist_last_num = cand.num
                saw_blank_since_sublist_item = False
                continue

        # Implicit sublist detection (even without a "Requirements:" cue):
        # If a candidate restarts at 1 with a DIFFERENT delimiter style than main_style,
        # AND a later candidate continues last_q_num + 1 in main_style, treat this run as a sublist.
        if cand.num == 1 and cand.style != main_style:
            if _has_later_outer_continuation(pos, last_q_num + 1, main_style):
                in_sublist_section = True
                sublist_last_num = 1
                saw_blank_since_sublist_item = False
                continue

        # Accept this candidate as a top-level question header.
        accepted.append(cand)
        accepted_line_set.add(idx)
        last_q_num = cand.num

    # Pass 3: Slice intro, question bodies, and closing boilerplate.
    first_q_line = accepted[0].line_idx
    raw_intro = normalize_text("\n".join(lines[:first_q_line]))
    intro_text = ""
    unclassified_blocks: list[str] = []
    warnings: list[str] = []

    if raw_intro:
        if _is_intro_boilerplate(raw_intro):
            intro_text = raw_intro
        else:
            # Keep the first heading line as intro context, flag the rest for review so nothing is silently lost.
            intro_paragraphs = raw_intro.split("\n\n")
            kept_intro: list[str] = []
            for para in intro_paragraphs:
                if _is_intro_boilerplate(para):
                    kept_intro.append(para)
                else:
                    unclassified_blocks.append(para)
            intro_text = "\n\n".join(kept_intro).strip()
            if unclassified_blocks:
                warnings.append(
                    "Some text before the first detected question could not be classified as a coding question and is shown below for review."
                )

    questions: list[ParsedQuestion] = []
    seen_numbers: dict[int, int] = {}
    outro_text = ""

    for q_pos, cand in enumerate(accepted):
        start_body = cand.line_idx + 1
        end_body = accepted[q_pos + 1].line_idx if q_pos + 1 < len(accepted) else len(lines)
        body_text = normalize_text("\n".join(lines[start_body:end_body]))

        title, inline_desc = _split_title_and_inline_description(cand.raw_rest)
        if inline_desc and body_text:
            description = f"{inline_desc}\n\n{body_text}"
        elif inline_desc:
            description = inline_desc
        else:
            description = body_text

        # Strip conversational closing lines only from the final question.
        if q_pos == len(accepted) - 1 and description:
            description, outro_text = _strip_closing_text(description)

        needs_review = False
        reasons: list[str] = []

        if cand.num in seen_numbers:
            needs_review = True
            reasons.append(f"Duplicate numbering ({cand.num}) detected.")
        seen_numbers[cand.num] = q_pos + 1

        if q_pos > 0:
            prev_num = accepted[q_pos - 1].num
            if cand.num > prev_num + 1:
                needs_review = True
                reasons.append(
                    f"Numbering jumped from {prev_num} to {cand.num} (possible missed question)."
                )
            elif cand.num < prev_num:
                needs_review = True
                reasons.append(
                    f"Numbering decreased from {prev_num} to {cand.num} (possible section reset or ambiguous boundary)."
                )

        if cand.style == "space" and main_style not in (None, "space"):
            needs_review = True
            reasons.append("Space-only numbering differs from main question format.")

        if not title.strip():
            needs_review = True
            reasons.append("Empty question title.")

        questions.append(
            ParsedQuestion(
                index=q_pos + 1,
                title=title,
                description=description,
                raw_number=cand.num,
                needs_review=needs_review,
                review_reason=" ".join(reasons),
            )
        )

    flagged_count = sum(1 for q in questions if q.needs_review)
    if flagged_count:
        warnings.append(
            f"{flagged_count} question(s) have numbering or boundary anomalies and are flagged for review."
        )

    suggested_group = suggest_group_name(
        document_title=document_title,
        intro_text=intro_text or raw_intro,
        source_name=source_name,
    )

    return ParseResult(
        questions=questions,
        suggested_group_name=suggested_group,
        intro_text=intro_text,
        outro_text=outro_text,
        unclassified_blocks=unclassified_blocks,
        warnings=warnings,
    )
