from __future__ import annotations

from pathlib import Path

from src.utils.logger import get_logger

logger = get_logger(__name__)


def ocr_available() -> bool:
    try:
        import fitz  # noqa: F401
        import pytesseract  # noqa: F401
        from PIL import Image  # noqa: F401

        return True
    except Exception:
        return False


def extract_text_with_ocr(pdf_path: str | Path, *, dpi: int = 200) -> str:
    """Render PDF pages to images and OCR them. Raises if OCR stack missing."""
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "OCR requires pytesseract + Pillow, and a system Tesseract install. "
            "pip install pytesseract pillow && brew install tesseract"
        ) from exc

    path = Path(pdf_path)
    doc = fitz.open(str(path))
    parts: list[str] = []
    try:
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            parts.append(pytesseract.image_to_string(img))
    finally:
        doc.close()

    text = "\n".join(parts).strip()
    logger.info("OCR extracted {} characters from {}", len(text), path.name)
    return text
