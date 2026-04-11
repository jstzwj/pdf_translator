import os
from .textwrap_local import fw_fill, fw_wrap
from .layout_model import LayoutAnalyzer

import yaml

__all__ = ["fw_fill", "fw_wrap", "LayoutAnalyzer"]

def load_config(base_config_path, override_config_path):
    with open(base_config_path, 'r') as base_file:
        base_config = yaml.safe_load(base_file)
    
    final_config = base_config

    if os.path.exists(override_config_path):
        with open(override_config_path, 'r') as override_file:
            override_config = yaml.safe_load(override_file)
            final_config = update(base_config, override_config)
    
    # Update the base config with the override config
    # This recursively updates nested dictionaries
    def update(d, u):
        for k, v in u.items():
            if isinstance(v, dict):
                d[k] = update(d.get(k, {}), v)
            else:
                d[k] = v
        return d

    return final_config


def draw_text(draw, processed_text, current_fnt, font_size, width, ygain):
    y = 0
    first = len(processed_text.split("\n")) > 1
    for l in processed_text.split("\n"):
        words = l.split(" ")
        words = [w for w in words if w]  # remove empty strings
        if not words:
            y += ygain
            first = False
            continue

        # Calculate total text width
        word_widths = [draw.textlength(w, font=current_fnt) for w in words]
        total_text_width = sum(word_widths)
        if first:
            total_text_width += 40

        # Calculate space between words to fill width (justify)
        num_gaps = max(len(words) - 1, 1)
        indent = 40 if first else 0
        space_length = (width - indent - total_text_width) / num_gaps
        max_space = font_size / 2.4
        if space_length > max_space:
            space_length = max_space
        if space_length < 0:
            space_length = 0

        x = indent if first else 0
        for i, word in enumerate(words):
            draw.text((x, y), word, font=current_fnt, fill="black")
            x += word_widths[i]
            if i < len(words) - 1:
                x += space_length
        y += ygain
        first = False