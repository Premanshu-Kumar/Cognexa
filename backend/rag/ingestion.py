"""
Document Ingestion Module
=========================
Handles text extraction from supported document formats:
  - PDF  (via pypdf)
  - TXT  (plain text: UTF-8, UTF-16 with BOM, or Windows-1252)
  - DOCX (via python-docx, including tables)

Each extractor returns a list of pages of raw text that downstream modules
(chunking, embedding) will clean and process further. Only PDFs have real
page numbers; other formats return a single page numbered None.
"""

import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# A small DOCX can expand to gigabytes; refuse to unpack more than this
MAX_DOCX_UNPACKED_BYTES = 200 * 1024 * 1024


class DocumentError(ValueError):
    """A problem with the file itself; the message is safe to show users."""


class DocumentIngestor:
    """Extracts text content from various document formats."""

    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}

    def __init__(self):
        self._extractors = {
            ".pdf": self._extract_from_pdf,
            ".txt": self._extract_from_txt,
            ".docx": self._extract_from_docx,
        }

    # ── public API ───────────────────────────────────────────

    def extract_text(
        self,
        file_path: str,
        source_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Extract text from a document file.

        Args:
            file_path:   Absolute or relative path to the document.
            source_name: Name to show in citations (default: the file's name).

        Returns:
            dict with keys:
                text      – extracted raw text
                pages     – list of {"page": int | None, "text": str}
                metadata  – file-level metadata (name, size, type, …)
                success   – bool
                error     – error message or None
        """
        path = Path(file_path)

        if not path.exists():
            return self._fail(f"File not found: {file_path}")

        ext = path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            return self._fail(
                f"Unsupported file format: '{ext}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        try:
            pages = self._extractors[ext](str(path))
            text = "\n\n".join(p["text"] for p in pages)
            if not text.strip():
                hint = " It may be a scanned PDF, which needs OCR." if ext == ".pdf" else ""
                raise DocumentError(f"Document contained no extractable text.{hint}")

            metadata = {
                "source": source_name or path.name,
                "file_type": ext.lstrip("."),
                "file_size_bytes": path.stat().st_size,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }
            logger.info(
                "Extracted %d characters from '%s'", len(text), metadata["source"]
            )
            return {
                "text": text,
                "pages": pages,
                "metadata": metadata,
                "success": True,
                "error": None,
            }

        except DocumentError as exc:
            logger.warning("Rejected '%s': %s", file_path, exc)
            return self._fail(str(exc))
        except Exception:
            logger.exception("Extraction failed for '%s'", file_path)
            return self._fail("The file is corrupted or could not be read")

    # ── private extractors ───────────────────────────────────

    @staticmethod
    def _extract_from_pdf(file_path: str) -> List[Dict[str, Any]]:
        """Extract the text of every page of a PDF."""
        from pypdf import PdfReader

        with open(file_path, "rb") as fh:
            if b"%PDF-" not in fh.read(1024):
                raise DocumentError("The file is not a valid PDF")

        reader = PdfReader(file_path)
        # Many PDFs are encrypted with an empty password and open normally
        if reader.is_encrypted and not reader.decrypt(""):
            raise DocumentError("The PDF is password-protected")

        pages: List[Dict[str, Any]] = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                pages.append({"page": number, "text": text})
            else:
                logger.debug("Page %d of '%s' yielded no text", number, file_path)
        return pages

    @staticmethod
    def _extract_from_txt(file_path: str) -> List[Dict[str, Any]]:
        """Read a plain-text file, detecting its encoding."""
        raw = Path(file_path).read_bytes()

        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = raw.decode("utf-16", errors="replace")
        elif b"\x00" in raw:
            raise DocumentError("The file is not a plain-text file")
        else:
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("cp1252", errors="replace")
        return [{"page": None, "text": text}]

    @staticmethod
    def _extract_from_docx(file_path: str) -> List[Dict[str, Any]]:
        """Extract paragraphs and tables from a Word document, in order."""
        from docx import Document
        from docx.table import Table

        if not zipfile.is_zipfile(file_path):
            raise DocumentError("The file is not a valid DOCX document")
        with zipfile.ZipFile(file_path) as archive:
            if "word/document.xml" not in archive.namelist():
                raise DocumentError("The file is not a valid DOCX document")
            if sum(i.file_size for i in archive.infolist()) > MAX_DOCX_UNPACKED_BYTES:
                raise DocumentError("The DOCX document is too large when unpacked")

        blocks: List[str] = []
        for block in Document(file_path).iter_inner_content():
            if isinstance(block, Table):
                rows = []
                for row in block.rows:
                    cells: List[str] = []
                    previous = None
                    for cell in row.cells:
                        # A merged cell is repeated once per column it spans
                        if cell._tc is not previous:
                            cells.append(" ".join(cell.text.split()))
                        previous = cell._tc
                    if any(cells):
                        rows.append(" | ".join(cells))
                if rows:
                    blocks.append("\n".join(rows))
            elif block.text.strip():
                blocks.append(block.text)
        return [{"page": None, "text": "\n\n".join(blocks)}]

    # ── helpers ──────────────────────────────────────────────

    @staticmethod
    def _fail(error: str) -> Dict[str, Any]:
        return {
            "text": "",
            "pages": [],
            "metadata": {},
            "success": False,
            "error": error,
        }
