import numpy as np
from tqdm import tqdm
from .base import FontBase

# Font mapping by language family
FONTS = {
    'chinese': {
        'family': 'msyh.ttc',
        'path': 'fonts/msyh.ttc',
    },
    'japanese': {
        'family': 'msyh.ttc',
        'path': 'fonts/msyh.ttc',
    },
    'korean': {
        'family': 'STXIHEI.TTF',
        'path': 'fonts/STXIHEI.TTF',
    },
    'latin': {
        'family': 'TimesNewRoman.ttf',
        'path': 'fonts/TimesNewRoman.ttf',
    },
}

CJK_LANGS = [
    'Chinese', 'Mandarin', 'Mandarin Chinese', 'Cantonese (Yue)', 'Wu', 'Min Nan',
    'Japanese', 'Korean',
]


def get_font_for_language(lang):
    if lang in CJK_LANGS:
        return FONTS['chinese']
    return FONTS['latin']


class SimpleFont(FontBase):
    FONT_SIZE = 29

    def init(self, cfg: dict):
        self.cfg = cfg

    def get_all_fonts(self, layout):

        for i, line in tqdm(enumerate(layout)):
            if line.type in ["text", "list", "title"]:
                image = line.image
                family, size, ygain = self.get_font_info(image, line.line_cnt)
                font_path = self.cfg.get('font_path') or f'fonts/{family}'
                line.font = { "family": family, "size": size, "ygain": ygain, "path": font_path }

        return layout

    def get_all_fonts_by_lang(self, layout, to_lang):
        font_cfg = get_font_for_language(to_lang)

        for i, line in tqdm(enumerate(layout)):
            if line.type in ["text", "list", "title"]:
                size, ygain = self._detect_from_ocr(line)
                if size is None:
                    # Fallback to image-based estimation
                    _, size, ygain = self.get_font_info(line.image, line.line_cnt)
                line.font = {
                    "family": font_cfg['family'],
                    "size": size,
                    "ygain": ygain,
                    "path": font_cfg['path'],
                }
            elif line.type in ("formula", "equation"):
                pass

        return layout

    def _detect_from_ocr(self, line):
        """Detect font size and line spacing from OCR line bounding boxes.

        Returns (font_size, ygain) or (None, None) if no OCR lines available.
        """
        if not line.ocr_lines or len(line.ocr_lines) == 0:
            return None, None

        boxes = [l["bbox"] for l in line.ocr_lines]
        line_heights = [b[3] - b[1] for b in boxes]
        avg_height = sum(line_heights) / len(line_heights)

        if avg_height < 2:
            return None, None

        # Font size ≈ line height (most fonts render at roughly the bbox height)
        font_size = round(avg_height)

        # Line spacing: average vertical distance between consecutive line bottoms
        if len(boxes) >= 2:
            # Sort by y-coordinate (top of box)
            sorted_boxes = sorted(boxes, key=lambda b: b[1])
            gaps = []
            for j in range(1, len(sorted_boxes)):
                prev_bottom = sorted_boxes[j - 1][3]
                curr_top = sorted_boxes[j][1]
                gap = curr_top - prev_bottom
                if gap >= 0:  # Only count forward gaps (ignore same-line boxes)
                    gaps.append(gap)
            if gaps:
                avg_gap = sum(gaps) / len(gaps)
                ygain = round(font_size + avg_gap)
            else:
                ygain = round(font_size * 1.2)
        else:
            ygain = round(font_size * 1.2)

        print(f"OCR detected: font_size={font_size}, ygain={ygain}, "
              f"avg_line_height={avg_height:.1f}, num_lines={len(boxes)}")
        return font_size, ygain

    def get_font_info(self, image: np.ndarray, line_cnt: int = 1):
        """Fallback: estimate font info from block image dimensions."""
        if image.ndim == 3:
            height, width, _ = image.shape
        else:
            height, width = image.shape

        font_size = height / line_cnt

        if font_size > 46:
            font_size = self.FONT_SIZE + 6
            ygain = 40
        elif font_size > 31:
            font_size = self.FONT_SIZE
            ygain = 33
        elif font_size > 28.5:
            font_size = self.FONT_SIZE - 3
            ygain = 30
        else:
            font_size = self.FONT_SIZE - 6
            ygain = 22

        return self.cfg.get('font_family', 'TimesNewRoman.ttf'), font_size, ygain
