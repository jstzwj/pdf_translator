import os
import re
import numpy as np
from PIL import Image
from tqdm import tqdm
from .base import OCRBase


class MineruOCR(OCRBase):
    """OCR using MinerU's PytorchPaddleOCR (detection + recognition pipeline).

    Runs text detection and recognition on each layout block image.
    """

    def init(self, cfg: dict):
        import os
        from mineru.model.ocr.pytorch_paddle import PytorchPaddleOCR

        # MinerU OCR uses MINERU_DEVICE_MODE env var for device selection
        device = cfg.get("device", "cpu")
        if device.lower() == "gpu":
            device = "cuda"
        os.environ["MINERU_DEVICE_MODE"] = device

        lang = cfg.get("lang", "ch")
        self.ocr_model = PytorchPaddleOCR(lang=lang)

    def get_all_text(self, layout) -> str:
        for i, line in tqdm(enumerate(layout)):
            if line.type in ["text", "list", "title"]:
                image = line.image
                text, ocr_lines = self.get_text_with_boxes(image)
                clean_text = re.sub(r"[^\S\n]+", " ", text.strip())
                line.text = clean_text
                line.line_cnt = text.count("\n") + 1
                line.ocr_lines = ocr_lines
            elif line.type in ("formula", "equation"):
                # Skip formula blocks - they will be preserved as-is
                line.text = None
                line.translated_text = None
        return layout

    def get_text(self, image):
        text, _ = self.get_text_with_boxes(image)
        return text

    def get_text_with_boxes(self, image):
        """Run OCR and return (text, ocr_lines) with per-line bounding boxes."""
        if image is None or image.size == 0:
            return "", []

        if not isinstance(image, np.ndarray):
            image = np.array(image)

        result = self.ocr_model.ocr(image, det=True, rec=True)

        if not result or result[0] is None:
            return "", []

        texts = []
        ocr_lines = []
        for item in result[0]:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                bbox_points, text_info = item
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 1:
                    texts.append(str(text_info[0]))
                    # bbox_points is a polygon: [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                    if isinstance(bbox_points, (list, np.ndarray)) and len(bbox_points) >= 2:
                        xs = [p[0] for p in bbox_points]
                        ys = [p[1] for p in bbox_points]
                        ocr_lines.append({
                            "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                            "text": str(text_info[0]),
                        })

        return "\n".join(texts), ocr_lines
