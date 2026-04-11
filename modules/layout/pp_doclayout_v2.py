import os
# Must be set before any paddle import to avoid PIR crash on Windows
os.environ['FLAGS_enable_pir_api'] = '0'
os.environ['FLAGS_use_mkldnn'] = '0'
os.environ['FLAGS_new_ir_enabled'] = '0'
os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pdf2image import convert_from_bytes, convert_from_path
from .base import LayoutBase
from utils.layout_model import Layout


class PPDocLayoutV2(LayoutBase):
    """Layout detection using PaddleX RT-DETR layout model.

    Uses the RT-DETR-H_layout_17cls model via PaddleX, which supports:
    - formula (math blocks - preserved without translation)
    - text, content (body text)
    - title, paragraph_title, doc_title (headings)
    - table, figure, algorithm (preserved)
    - reference, footnote, footer, header (structural)
    """

    def init(self, cfg: dict):
        import os
        os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
        from paddlex.inference.utils.pp_option import PaddlePredictorOption
        from paddlex.inference.models import create_predictor

        # Normalize device: PaddleX uses 'gpu' not 'cuda'
        device = cfg.get("device", "cpu")
        if device.lower().startswith("cuda"):
            device = "gpu" + device[4:]
        elif device.lower() == "cuda":
            device = "gpu"

        # Check GPU availability - PaddleX's auto-switch loses enable_new_ir=False
        # so we must fall back to CPU ourselves to preserve the option
        if device.lower().startswith("gpu"):
            try:
                import paddle
                gpu_count = paddle.device.cuda.device_count()
                if gpu_count == 0:
                    print("No GPU available, falling back to CPU for layout detection")
                    device = "cpu"
            except Exception:
                print("Failed to check GPU availability, falling back to CPU for layout detection")
                device = "cpu"

        # Configure PaddleOption to avoid PIR/mkldnn bug on Windows
        opt = PaddlePredictorOption()
        opt.device = device
        opt.enable_new_ir = False
        opt.run_mode = 'paddle'  # No mkldnn to avoid PIR crash
        opt.cpu_threads = cfg.get("cpu_threads", 4)

        self.threshold = cfg.get("threshold", 0.5)
        self.DPI = cfg.get("DPI", 200)

        # Create object detection model for layout
        self.det_model = create_predictor(
            "RT-DETR-H_layout_17cls",
            device=device,
            pp_option=opt,
        )

    def _run_detection(self, image):
        """Run detection on a single BGR numpy image."""
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        results = list(self.det_model(image))
        return results

    def get_single_layout(self, image):
        """Run layout detection on a single image (PIL or numpy) and return list of Layout objects."""
        # Convert PIL image to numpy array if needed
        if not isinstance(image, np.ndarray):
            from PIL import Image
            if isinstance(image, Image.Image):
                img_array = np.array(image.convert('RGB'), dtype=np.uint8)
                # Convert RGB to BGR for PaddleX
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_array = np.array(image, dtype=np.uint8)
        else:
            img_array = image

        try:
            results = self._run_detection(img_array)
        except Exception as e:
            print(f"Layout detection error: {e}")
            return []

        layouts = []
        h, w = img_array.shape[:2]

        for result in results:
            # Result is dict-like: keys=['input_path', 'page_index', 'input_img', 'boxes']
            boxes = result.get('boxes', [])
            if not boxes:
                continue

            for item in boxes:
                if not isinstance(item, dict):
                    continue

                score = item.get('score', 0)
                if score < self.threshold:
                    continue

                label_id = item.get('cls_id', -1)
                label_str = item.get('label', 'text')

                # Normalize label
                layout_type = label_str.lower().replace(" ", "_")

                # Get bbox [x1, y1, x2, y2]
                bbox = item.get('coordinate', item.get('bbox', None))
                if bbox is None or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = [int(b) for b in bbox[:4]]

                # Clamp coordinates
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                if x2 <= x1 or y2 <= y1:
                    continue

                box_np = np.array([x1, y1, x2, y2], dtype=int)
                layout = Layout(
                    type=layout_type,
                    bbox=box_np,
                    score=float(score),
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
            result = self.get_single_layout(np.array(image.convert('RGB'), dtype=np.uint8))
            images.append(image)
            data.append(result)

        return data, images
