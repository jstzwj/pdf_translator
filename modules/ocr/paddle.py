import re
from PIL import Image
from tqdm import tqdm
from .base import OCRBase


class PaddleOCRVL(OCRBase):
    def init(self, cfg: dict):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForImageTextToText.from_pretrained(
            "PaddlePaddle/PaddleOCR-VL-1.5",
            dtype=torch.bfloat16,
            device_map=device,
        ).eval()
        self.processor = AutoProcessor.from_pretrained("PaddlePaddle/PaddleOCR-VL-1.5")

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
        pil_image = Image.fromarray(image).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": "OCR:"},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs, max_new_tokens=512, do_sample=False
        )
        result = self.processor.decode(
            outputs[0][inputs["input_ids"].shape[-1] : -1],
            skip_special_tokens=True,
        )
        return result
