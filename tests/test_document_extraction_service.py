from __future__ import annotations

import io
import unittest

from docx import Document
from pypdf import PdfWriter

from services.document_extraction_service import (
    DocumentExtractionError,
    ScannedPDFError,
    extract_from_docx,
    extract_from_pasted_text,
    extract_from_pdf,
    normalize_text,
)


def _build_minimal_text_pdf(lines: list[str], title: str = "") -> bytes:
    """Build a valid single-page PDF containing Helvetica text without external tools."""
    escaped = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in lines
    ]
    stream_cmds = ["BT", "/F1 12 Tf", "72 740 Td", "16 TL"]
    for idx, text in enumerate(escaped):
        if idx == 0:
            stream_cmds.append(f"({text}) Tj")
        else:
            stream_cmds.append(f"T* ({text}) Tj")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1")

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]
    info_ref = b""
    if title:
        safe_title = title.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        objects.append(f"6 0 obj\n<< /Title ({safe_title}) >>\nendobj\n".encode("latin-1"))
        info_ref = b" /Info 6 0 R"

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buf.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R".encode("latin-1")
        + info_ref
        + f" >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


def _build_blank_pdf() -> bytes:
    """Build a valid PDF with one blank page (simulating a scanned/non-text PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _build_docx_bytes(
    paragraphs: list[tuple[str, str | None]],
    core_title: str = "",
) -> bytes:
    doc = Document()
    if core_title:
        doc.core_properties.title = core_title
    for text, style in paragraphs:
        if style:
            doc.add_paragraph(text, style=style)
        else:
            doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestDocumentExtractionService(unittest.TestCase):
    def test_normalize_text_preserves_indentation_and_collapses_blanks(self) -> None:
        raw = "1) Demo\r\n\r\n\r\n    def f():\r\n        return 1\u00a0\r\n"
        norm = normalize_text(raw)
        self.assertEqual(norm, "1) Demo\n\n    def f():\n        return 1")

    def test_pasted_text_valid_and_empty(self) -> None:
        res = extract_from_pasted_text("1) Palindrome\nCheck palindrome.")
        self.assertEqual(res.source_type, "text")
        self.assertIn("1) Palindrome", res.text)

        with self.assertRaises(DocumentExtractionError):
            extract_from_pasted_text("   \n\t  ")

    def test_pdf_extraction_success_and_metadata_title(self) -> None:
        pdf_bytes = _build_minimal_text_pdf(
            [
                "1) Palindrome",
                "Write a program to check palindrome.",
                "2) Factorial",
                "Calculate factorial.",
            ],
            title="Python Programming Practice",
        )
        res = extract_from_pdf(pdf_bytes, filename="practice.pdf")
        self.assertEqual(res.source_type, "pdf")
        self.assertEqual(res.page_count, 1)
        self.assertEqual(res.document_title, "Python Programming Practice")
        self.assertIn("1) Palindrome", res.text)
        self.assertIn("2) Factorial", res.text)

    def test_pdf_empty_malformed_and_scanned_detection(self) -> None:
        with self.assertRaises(DocumentExtractionError):
            extract_from_pdf(b"", filename="empty.pdf")

        with self.assertRaises(DocumentExtractionError):
            extract_from_pdf(b"not a real pdf", filename="broken.pdf")

        blank_pdf = _build_blank_pdf()
        with self.assertRaises(ScannedPDFError) as ctx:
            extract_from_pdf(blank_pdf, filename="scanned.pdf")
        self.assertIn("OCR is not currently supported", str(ctx.exception))

    def test_docx_extraction_paragraphs_and_automatic_numbering(self) -> None:
        docx_bytes = _build_docx_bytes(
            [
                ("Python Strings Practice", "Heading 1"),
                ("Reverse a string", "List Number"),
                ("Check palindrome", "List Number"),
                ("Count vowels", "List Number"),
            ],
        )
        res = extract_from_docx(docx_bytes, filename="strings.docx")
        self.assertEqual(res.source_type, "docx")
        self.assertEqual(res.document_title, "Python Strings Practice")
        self.assertIn("1. Reverse a string", res.text)
        self.assertIn("2. Check palindrome", res.text)
        self.assertIn("3. Count vowels", res.text)

    def test_docx_empty_and_malformed(self) -> None:
        empty_docx = _build_docx_bytes([("   ", None)])
        with self.assertRaises(DocumentExtractionError):
            extract_from_docx(empty_docx, filename="empty.docx")

        with self.assertRaises(DocumentExtractionError):
            extract_from_docx(b"not a zip docx", filename="corrupt.docx")


if __name__ == "__main__":
    unittest.main()
