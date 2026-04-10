import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pdf2image import convert_from_bytes, convert_from_path
from .base import LayoutBase
from utils.layout_model import Layout


# Layout types we care about for translation
TRANSLATABLE_TYPES = {"text", "list", "title"}
# Formula/equation types that should be preserved without translation
FORMULA_TYPES = {"formula", "equation"}


class PPDocLayoutV2(LayoutBase):
    def init(self, cfg: dict):
        import torch
        from transformers import AutoModelForObjectDetection, AutoImageProcessor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = cfg.get("model", "PaddlePaddle/PP-DocLayoutV2")
        self.processor = AutoImageProcessor.from_pretrained(self.model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(
            self.model_name,
            ignore_mismatched_sizes=True,
        ).to(device).eval()
        self.device = device
        self.threshold = cfg.get("threshold", 0.5)
        self.DPI = cfg.get("DPI", 200)

        # Build id->type mapping from model config
        id2label = self.model.config.id2label
        # Normalize labels to lowercase for consistency
        self._id_to_type = {
            k: v.lower().replace(" ", "_") for k, v in id2label.items()
        }

    def get_single_layout(self, image):
        """Run layout detection on a single PIL/cv2 image and return list of Layout objects."""
        if isinstance(image, np.ndarray):
            pil_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            pil_image = image

        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_object_detection(
            outputs,
            threshold=self.threshold,
            target_sizes=[pil_image.size[::-1]],
        )[0]

        layouts = []
        img_array = np.array(image, dtype=np.uint8) if isinstance(image, np.ndarray) else np.array(pil_image, dtype=np.uint8)

        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box_np = box.cpu().numpy().astype(int)
            x1, y1, x2, y2 = box_np
            layout_type = self._id_to_type.get(label.item(), "text")

            layouts.append(
                Layout(
                    type=layout_type,
                    bbox=box_np,
                    score=score.item(),
                )
            )

        for layout in layouts:
            layout.image = img_array[
                int(layout.bbox[1]) : int(layout.bbox[3]),
                int(layout.bbox[0]) : int(layout.bbox[2]),
            ].copy()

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
