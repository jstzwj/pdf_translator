import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pdf2image import convert_from_bytes, convert_from_path
from .base import LayoutBase
from utils.layout_model import Layout


# MinerU's 25 labels mapped to pipeline types
LABEL_MAP = {
    "text": "text",
    "content": "text",
    "abstract": "text",
    "aside_text": "text",
    "vertical_text": "text",
    "footnote": "text",
    "vision_footnote": "text",
    "figure_title": "text",
    "paragraph_title": "title",
    "doc_title": "title",
    "reference": "list",
    "reference_content": "list",
    "display_formula": "formula",
    "inline_formula": "formula",
    "formula_number": "formula",
    "table": "table",
    "image": "figure",
    "chart": "figure",
    "algorithm": "figure",
    "seal": "figure",
    "footer_image": "figure",
    "header_image": "figure",
    "footer": "text",
    "header": "text",
    "number": "text",
}


class MineruLayout(LayoutBase):
    """Layout detection using MinerU's PP-DocLayoutV2 model (PyTorch-based RT-DETR).

    Detects 25 document element types and maps them to pipeline types:
    - text, title → OCR + translate + draw
    - list → OCR + translate + draw
    - formula → preserved as-is
    - table, figure → preserved as-is
    """

    def init(self, cfg: dict):
        from mineru.model.layout.pp_doclayoutv2 import PPDocLayoutV2LayoutModel
        from mineru.utils.enum_class import ModelPath
        from mineru.utils.models_download_utils import auto_download_and_get_model_root_path

        device = cfg.get("device", "cpu")
        if device.lower() == "gpu":
            device = "cuda"

        threshold = cfg.get("threshold", 0.5)

        model_path = os.path.join(
            auto_download_and_get_model_root_path(ModelPath.pp_doclayout_v2),
            ModelPath.pp_doclayout_v2,
        )

        self.det_model = PPDocLayoutV2LayoutModel(
            weight=model_path,
            device=device,
            conf=threshold,
        )
        self.DPI = cfg.get("DPI", 200)

    def get_single_layout(self, image):
        """Run layout detection on a single image (PIL or numpy) and return list of Layout objects."""
        from PIL import Image as PILImage

        # Get image array for cropping
        if isinstance(image, np.ndarray):
            img_array = image
        elif isinstance(image, PILImage.Image):
            img_array = np.array(image.convert("RGB"), dtype=np.uint8)
        else:
            img_array = np.array(image, dtype=np.uint8)

        h, w = img_array.shape[:2]

        try:
            results = self.det_model.predict(image)
        except Exception as e:
            print(f"Layout detection error: {e}")
            return []

        layouts = []
        for item in results:
            bbox = item.get("bbox", None)
            if bbox is None or len(bbox) < 4:
                continue

            x1, y1, x2, y2 = [int(b) for b in bbox[:4]]

            # Clamp coordinates
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            # Map MinerU label to pipeline type
            label = item.get("label", "text").lower().replace(" ", "_")
            layout_type = LABEL_MAP.get(label, "text")

            layout = Layout(
                type=layout_type,
                bbox=np.array([x1, y1, x2, y2], dtype=int),
                score=float(item["score"]),
            )
            layout.image = img_array[y1:y2, x1:x2].copy()
            layouts.append(layout)

        return layouts

    def get_layout(self, pdf_path_or_bytes, p_from, p_to):
        """Run layout detection on all pages of a PDF."""
        if isinstance(pdf_path_or_bytes, Path):
            pdf_images = convert_from_path(pdf_path_or_bytes, dpi=self.DPI)
        else:
            pdf_images = convert_from_bytes(pdf_path_or_bytes, dpi=self.DPI)

        data = []
        images = []
        for i, image in tqdm(enumerate(pdf_images)):
            if i < p_from:
                continue
            if i > p_to and p_to != 0:
                break
            result = self.get_single_layout(image)
            images.append(image)
            data.append(result)

        return data, images
