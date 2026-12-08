from src.ingestion.ocr import ocr_available


def test_ocr_available_is_bool():
    assert isinstance(ocr_available(), bool)
