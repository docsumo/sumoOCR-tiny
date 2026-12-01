"""SumoOCR tiny: fast CPU OCR for business documents in Latin-script languages.

    from sumoocr import SumoOCR
    ocr = SumoOCR()
    for line in ocr("invoice.png"):
        print(line.text, line.conf, line.box)
"""
from .ocr import Line, SumoOCR

__all__ = ["SumoOCR", "Line"]
__version__ = "0.1.0"
