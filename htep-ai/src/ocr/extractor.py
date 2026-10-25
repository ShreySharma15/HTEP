# src/ocr/extractor.py
#
# Server-side OCR. It is the fallback for browsers without WebGPU: the site
# normally reads documents in the browser with PaddleOCR's PP-OCRv6 medium
# models (public/ocr.js). Engine comparison on tests/ground_truth.json and 7
# real handwritten prescriptions (Oct 2026) kept two engines, this one and the
# browser one; Tesseract, the block ICR and the PaddleOCR framework (same
# models as the browser, ~6x slower here) were removed.

from dataclasses import dataclass
from typing import Dict, List
import cv2
import numpy as np
import pypdfium2 as pdfium

from src.config import MAX_PDF_PAGES, OCR_DET_MODEL_PATH, OCR_REC_MODEL_PATH


class DocumentTooLargeError(ValueError):
    """The upload is over a processing limit, e.g. too many PDF pages."""


def render_pdf_pages(pdf_path, dpi: int = 200, first_n: int = None):
    """Yield the PDF's pages as BGR images, one at a time to keep memory flat.

    pypdfium2 is a self-contained wheel; pdf2image needed the Poppler program,
    which serverless hosts such as Vercel don't have.
    """
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        count = len(pdf) if first_n is None else min(first_n, len(pdf))
        for i in range(count):
            page = pdf[i]
            image = page.render(scale=dpi / 72).to_pil().convert("RGB")
            page.close()
            yield cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    finally:
        pdf.close()


def pdf_page_count(pdf_path) -> int:
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(pdf)
    finally:
        pdf.close()


@dataclass
class OCRPage:
    """Text of one image or PDF page, with the mean recognition confidence (0-1)."""
    text: str
    confidence: float


class OCRExtractor:
    """
    RapidOCR on ONNX Runtime:
      - read_image(path) -> OCRPage
      - read_pdf(path) -> [OCRPage, ...]
      - extract_from_image / extract_from_pdf: plain text (evaluation scripts)
    """

    engine_name = "rapid"

    def __init__(self):
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        # PP-OCRv6 small detection + the English PP-OCRv5 mobile recognizer
        # (the one PaddleOCR used with lang="en") on ONNX Runtime: no
        # PaddlePaddle install and several times faster on CPU. On
        # tests/ground_truth.json the CER is 0.63% (PaddleOCR: 1.45%). The
        # default multilingual recognizer scored 0.92% there but misread
        # labels on real handwriting ("neme", "601F"), so it is not used.
        # The models are committed under models/ocr/ and loaded by path:
        # RapidOCR would otherwise download them into its package folder,
        # which is read-only on serverless hosts.
        self._rapid = RapidOCR(params={
            "Global.use_cls": False,
            "Det.model_path": str(OCR_DET_MODEL_PATH),
            "Rec.model_path": str(OCR_REC_MODEL_PATH),
            "Rec.lang_type": LangRec.EN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        })
        # Models load on first use; load them now so the first upload
        # doesn't pay for it.
        warmup = np.full((48, 160, 3), 255, dtype=np.uint8)
        cv2.putText(warmup, "Rx 10mg", (5, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        self._rapid(warmup)

        print(f"[OK] OCRExtractor initialized with engine: {self.engine_name}")

    def _ocr_page(self, image_input) -> OCRPage:
        """Run RapidOCR on an image (path string or numpy array)."""
        result = self._rapid(image_input)
        texts = list(result.txts or [])
        scores = [float(s) for s in (result.scores or [])]
        confidence = sum(scores) / len(scores) if scores else 0.0
        return OCRPage("\n".join(texts).strip(), round(confidence, 3))

    # ──────────────── PUBLIC API ────────────────

    def read_image(self, image_path: str) -> OCRPage:
        return self._ocr_page(str(image_path))

    def read_pdf(self, pdf_path: str, dpi: int = 200) -> List[OCRPage]:
        # 200 DPI reads the same text as 300 DPI on our samples, faster and in less memory
        page_count = pdf_page_count(pdf_path)
        if page_count > MAX_PDF_PAGES:
            raise DocumentTooLargeError(
                f"This PDF has {page_count} pages; the limit is {MAX_PDF_PAGES}. "
                "Upload the prescription pages only."
            )
        return [self._ocr_page(image) for image in render_pdf_pages(pdf_path, dpi)]

    def extract_from_image(self, image_path: str) -> str:
        """Plain-text OCR of an image (used by the evaluation scripts)."""
        return self.read_image(image_path).text

    def extract_from_pdf(self, pdf_path: str, dpi: int = 200) -> Dict[int, str]:
        """Plain-text OCR of a PDF: {page_num: text}."""
        return {i: page.text for i, page in enumerate(self.read_pdf(pdf_path, dpi), start=1)}
