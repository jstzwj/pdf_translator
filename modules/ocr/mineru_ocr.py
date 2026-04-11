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
                text = self.get_text(image)
                clean_text = re.sub(r"[^\S\n]+", " ", text.strip())
                line.text = clean_text
                line.line_cnt = text.count("\n") + 1
            elif line.type in ("formula", "equation"):
                # Skip formula blocks - they will be preserved as-is
                line.text = None
                line.translated_text = None
        return layout

    def get_text(self, image):
        """Run OCR on a cropped layout block image and return extracted text."""
        if image is None or image.size == 0:
            return ""

        # Ensure image is BGR numpy array (OpenCV convention used by MinerU)
        if not isinstance(image, np.ndarray):
            image = np.array(image)

        result = self.ocr_model.ocr(image, det=True, rec=True)

        if not result or result[0] is None:
            return ""

        # Concatenate all recognized text lines
        texts = []
        for item in result[0]:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                text_info = item[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 1:
                    texts.append(str(text_info[0]))

        return "\n".join(texts)
