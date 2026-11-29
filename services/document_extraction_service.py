from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from typing import Any, Literal

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SourceType = Literal["pdf", "docx", "text"]

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")
_ALREADY_NUMBERED_RE = re.compile(r"^\s*\d+\s*[\)\.\:\-]\s+")


class DocumentExtractionError(ValueError):
    """Raised when input document or pasted text cannot be extracted."""


class ScannedPDFError(DocumentExtractionError):
    """Raised when a PDF contains no meaningful extractable text (OCR unsupported)."""


@dataclass(frozen=True)
class DocumentExtractionResult:
    text: str
    source_type: SourceType
    source_name: str
    document_title: str = ""
    page_count: int | None = None
    warnings: tuple[str, ...] = ()


def normalize_text(raw_text: str) -> str:
    """Normalize line endings, invisible characters, and excessive blank lines.

    Leading indentation on non-empty lines is preserved so code snippets and
    indented subpoints keep their structure.
    """
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = _ZERO_WIDTH_RE.sub("", text)

    lines: list[str] = []
    for line in text.split("\n"):
        if line.strip() == "":
            lines.append("")
        else:
            lines.append(line.rstrip())

    normalized = "\n".join(lines)
    normalized = _MULTI_BLANK_RE.sub("\n\n", normalized)
    return normalized.strip()


def _pdf_page_has_images(page: Any) -> bool:
    try:
        if getattr(page, "images", None):
            return len(page.images) > 0
    except Exception:
        pass
    try:
        resources = page.get("/Resources")
        if resources and "/XObject" in resources:
            xobjects = resources["/XObject"].get_object()
            for obj in xobjects.values():
                resolved = obj.get_object()
                if resolved.get("/Subtype") == "/Image":
                    return True
    except Exception:
        pass
    return False


def extract_from_pdf(data: bytes, filename: str = "document.pdf") -> DocumentExtractionResult:
    """Extract readable text in reading order from a local PDF byte payload."""
    if not data:
        raise DocumentExtractionError("The uploaded PDF file is empty.")

    try:
        reader = PdfReader(io.BytesIO(data))
    except (PdfReadError, Exception) as exc:
        raise DocumentExtractionError(
            f"Could not read PDF file '{filename}'. The file may be corrupted or malformed."
        ) from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise DocumentExtractionError(
                "This PDF is password-protected and cannot be imported."
            ) from exc
        if not decrypted:
            raise DocumentExtractionError(
                "This PDF is password-protected and cannot be imported."
            )

    page_count = len(reader.pages)
    if page_count == 0:
        raise DocumentExtractionError("The uploaded PDF contains no pages.")

    doc_title = ""
    try:
        if reader.metadata and reader.metadata.title:
            doc_title = str(reader.metadata.title).strip()
    except Exception:
        doc_title = ""

    page_texts: list[str] = []
    has_images = False
    warnings: list[str] = []

    for page in reader.pages:
        if not has_images and _pdf_page_has_images(page):
            has_images = True
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
            warnings.append("Some PDF page content could not be extracted cleanly.")
        cleaned = normalize_text(extracted)
        if cleaned:
            page_texts.append(cleaned)

    full_text = normalize_text("\n\n".join(page_texts))
    alnum_count = sum(1 for ch in full_text if ch.isalnum())

    if alnum_count < 3:
        if has_images:
            raise ScannedPDFError(
                "This PDF appears to contain scanned images without extractable text. "
                "OCR is not currently supported. Please upload a text-based PDF, DOCX, or paste the questions directly."
            )
        raise ScannedPDFError(
            "No extractable text was found in this PDF. If it is a scanned document, "
            "OCR is not currently supported. Please upload a text-based PDF, DOCX, or paste the text directly."
        )

    return DocumentExtractionResult(
        text=full_text,
        source_type="pdf",
        source_name=filename,
        document_title=doc_title,
        page_count=page_count,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _parse_docx_numbering_formats(doc: Any) -> dict[tuple[str, int], tuple[str, int]]:
    """Map (numId, ilvl) -> (numFmt, start_value) from Word's numbering.xml."""
    formats: dict[tuple[str, int], tuple[str, int]] = {}
    try:
        numbering_part = doc.part.numbering_part
    except Exception:
        return formats

    if numbering_part is None or getattr(numbering_part, "element", None) is None:
        return formats

    root = numbering_part.element
    abstract_levels: dict[str, dict[int, tuple[str, int]]] = {}

    for abstract_num in root.findall(f"{{{_W_NS}}}abstractNum"):
        abs_id = abstract_num.get(f"{{{_W_NS}}}abstractNumId")
        if abs_id is None:
            continue
        lvl_map: dict[int, tuple[str, int]] = {}
        for lvl in abstract_num.findall(f"{{{_W_NS}}}lvl"):
            ilvl_str = lvl.get(f"{{{_W_NS}}}ilvl")
            if ilvl_str is None:
                continue
            try:
                ilvl = int(ilvl_str)
            except ValueError:
                continue
            num_fmt_el = lvl.find(f"{{{_W_NS}}}numFmt")
            start_el = lvl.find(f"{{{_W_NS}}}start")
            num_fmt = num_fmt_el.get(f"{{{_W_NS}}}val", "decimal") if num_fmt_el is not None else "decimal"
            start_val = 1
            if start_el is not None:
                try:
                    start_val = int(start_el.get(f"{{{_W_NS}}}val", "1"))
                except ValueError:
                    start_val = 1
            lvl_map[ilvl] = (num_fmt, start_val)
        abstract_levels[abs_id] = lvl_map

    for num in root.findall(f"{{{_W_NS}}}num"):
        num_id = num.get(f"{{{_W_NS}}}numId")
        abs_ref = num.find(f"{{{_W_NS}}}abstractNumId")
        if num_id is None or abs_ref is None:
            continue
        abs_id = abs_ref.get(f"{{{_W_NS}}}val")
        if abs_id not in abstract_levels:
            continue

        lvl_map = dict(abstract_levels[abs_id])
        # Apply per-num start overrides if present.
        for override in num.findall(f"{{{_W_NS}}}lvlOverride"):
            ilvl_str = override.get(f"{{{_W_NS}}}ilvl")
            start_ovr = override.find(f"{{{_W_NS}}}startOverride")
            if ilvl_str is not None and start_ovr is not None:
                try:
                    ilvl = int(ilvl_str)
                    start_val = int(start_ovr.get(f"{{{_W_NS}}}val", "1"))
                    fmt = lvl_map.get(ilvl, ("decimal", 1))[0]
                    lvl_map[ilvl] = (fmt, start_val)
                except ValueError:
                    continue

        for ilvl, pair in lvl_map.items():
            formats[(num_id, ilvl)] = pair

    return formats


def _extract_num_pr_from_ppr(p_pr: Any) -> tuple[str, int] | None:
    if p_pr is None:
        return None
    num_pr = p_pr.find(f"{{{_W_NS}}}numPr")
    if num_pr is None:
        return None
    num_id_el = num_pr.find(f"{{{_W_NS}}}numId")
    ilvl_el = num_pr.find(f"{{{_W_NS}}}ilvl")
    if num_id_el is None:
        return None
    num_id = num_id_el.get(f"{{{_W_NS}}}val")
    if not num_id or num_id == "0":
        return None
    ilvl = 0
    if ilvl_el is not None:
        try:
            ilvl = int(ilvl_el.get(f"{{{_W_NS}}}val", "0"))
        except ValueError:
            ilvl = 0
    return num_id, ilvl


def _get_paragraph_num_pr(paragraph: Any) -> tuple[str, int] | None:
    """Return (numId, ilvl) from paragraph XML or its inherited Word style."""
    direct = _extract_num_pr_from_ppr(getattr(paragraph._p, "pPr", None))
    if direct is not None:
        return direct

    # Word styles like "List Number" store w:numPr on the style element itself.
    style = getattr(paragraph, "style", None)
    visited: set[int] = set()
    while style is not None and id(style) not in visited:
        visited.add(id(style))
        style_el = getattr(style, "element", None)
        style_ppr = style_el.find(f"{{{_W_NS}}}pPr") if style_el is not None else None
        inherited = _extract_num_pr_from_ppr(style_ppr)
        if inherited is not None:
            return inherited
        style_name = (getattr(style, "name", "") or "").lower()
        if style_name.startswith("list number"):
            # "List Number" -> level 0, "List Number 2" -> level 1, etc.
            parts = style_name.split()
            ilvl = int(parts[-1]) - 1 if parts and parts[-1].isdigit() else 0
            return ("__style_list_number__", max(0, ilvl))
        style = getattr(style, "base_style", None)

    return None


def extract_from_docx(data: bytes, filename: str = "document.docx") -> DocumentExtractionResult:
    """Extract text from a DOCX file, preserving paragraphs and Word numbered lists."""
    if not data:
        raise DocumentExtractionError("The uploaded DOCX file is empty.")

    try:
        doc = Document(io.BytesIO(data))
    except (PackageNotFoundError, zipfile.BadZipFile, ValueError, Exception) as exc:
        raise DocumentExtractionError(
            f"Could not read DOCX file '{filename}'. Please ensure it is a valid Microsoft Word (.docx) document."
        ) from exc

    doc_title = ""
    try:
        if doc.core_properties and doc.core_properties.title:
            doc_title = str(doc.core_properties.title).strip()
    except Exception:
        doc_title = ""

    num_formats = _parse_docx_numbering_formats(doc)
    counters: dict[tuple[str, int], int] = {}
    lines: list[str] = []

    for para in doc.paragraphs:
        raw_text = para.text
        stripped = raw_text.strip()
        if not stripped:
            lines.append("")
            continue

        style_name = (para.style.name or "").lower() if para.style is not None else ""
        if not doc_title and style_name in ("title", "heading 1"):
            doc_title = stripped

        num_info = _get_paragraph_num_pr(para)
        if num_info is not None and not _ALREADY_NUMBERED_RE.match(stripped):
            num_id, ilvl = num_info
            # Reset deeper levels for the same numId when a higher level advances.
            deeper_keys = [k for k in counters if k[0] == num_id and k[1] > ilvl]
            for k in deeper_keys:
                del counters[k]

            num_fmt, start_val = num_formats.get((num_id, ilvl), ("decimal", 1))
            if num_fmt == "bullet":
                indent = "  " * ilvl
                lines.append(f"{indent}- {stripped}")
            else:
                key = (num_id, ilvl)
                if key not in counters:
                    counters[key] = start_val
                else:
                    counters[key] += 1
                indent = "  " * ilvl
                lines.append(f"{indent}{counters[key]}. {stripped}")
        else:
            # Preserve any leading indentation on code-like lines.
            lines.append(raw_text.rstrip())

    full_text = normalize_text("\n".join(lines))
    if not full_text:
        raise DocumentExtractionError("The uploaded DOCX document contains no extractable text.")

    return DocumentExtractionResult(
        text=full_text,
        source_type="docx",
        source_name=filename,
        document_title=doc_title,
        page_count=None,
        warnings=(),
    )


def extract_from_pasted_text(text: str) -> DocumentExtractionResult:
    """Validate and normalize pasted plain text."""
    normalized = normalize_text(text or "")
    if not normalized:
        raise DocumentExtractionError("Pasted text is empty. Please paste one or more coding questions.")

    return DocumentExtractionResult(
        text=normalized,
        source_type="text",
        source_name="Pasted Text",
        document_title="",
        page_count=None,
        warnings=(),
    )
