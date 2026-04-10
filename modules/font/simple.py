import re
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
                image = line.image
                _, size, ygain = self.get_font_info(image, line.line_cnt)
                line.font = {
                    "family": font_cfg['family'],
                    "size": size,
                    "ygain": ygain,
                    "path": font_cfg['path'],
                }
            elif line.type in ("formula", "equation"):
                # Formula blocks don't need font changes
                pass

        return layout

    def get_font_info(self, image: np.ndarray, line_cnt: int = 1):
        if image.ndim == 3:
            height, width, _ = image.shape
        else:
            height, width = image.shape

        font_size = height / line_cnt

        print(f"width: {width}, height: {height}, fs: {font_size}")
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
