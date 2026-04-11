import tempfile
import threading
from pathlib import Path
from typing import List, Tuple, Union

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for thread safety
import matplotlib.pyplot as plt
import numpy as np
import PyPDF2
from pdf2image import convert_from_bytes, convert_from_path
from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from utils import fw_fill, draw_text


class TranslateWorker(QThread):
    """Background worker thread that runs the PDF translation pipeline."""

    progress = Signal(int, int)           # current_page, total_pages
    page_done = Signal(int, QImage)       # page_index, preview image
    finished = Signal(str)                # path to merged PDF
    error = Signal(str)                   # error message

    DPI = 200

    def __init__(
        self,
        pdf_path: str,
        layout_engine,
        ocr_engine,
        translator,
        font_engine,
        from_lang: str,
        to_lang: str,
        p_from: int = 0,
        p_to: int = 0,
        side_by_side: bool = False,
    ):
        super().__init__()
        self.pdf_path = pdf_path
        self.layout_engine = layout_engine
        self.ocr_engine = ocr_engine
        self.translator = translator
        self.font_engine = font_engine
        self.from_lang = from_lang
        self.to_lang = to_lang
        self.p_from = p_from
        self.p_to = p_to
        self.side_by_side = side_by_side
        self._cancelled = False
        self._pause_event = threading.Event()
        self._pause_event.set()  # not paused by default

    def cancel(self):
        self._cancelled = True
        self._pause_event.set()  # unblock if paused

    def pause(self):
        self._pause_event.clear()

    def resume(self):
        self._pause_event.set()

    @property
    def is_paused(self):
        return not self._pause_event.is_set()

    def run(self):
        try:
            self._translate_pdf()
        except Exception as e:
            self.error.emit(str(e))

    def _translate_pdf(self):
        pdf_path_or_bytes = self.pdf_path
        p_from = self.p_from
        p_to = self.p_to
        side_by_side = self.side_by_side

        temp_dir = tempfile.mkdtemp()
        output_dir = Path(temp_dir)

        if isinstance(pdf_path_or_bytes, Path):
            pdf_images = convert_from_path(pdf_path_or_bytes, dpi=self.DPI)
        else:
            pdf_images = convert_from_path(pdf_path_or_bytes, dpi=self.DPI)

        pdf_files = []
        total_pages = len(pdf_images)
        p_from_actual = max(p_from, 0)
        p_to_actual = p_to if p_to > 0 else total_pages - 1
        pages_to_process = p_to_actual - p_from_actual + 1

        reached_references = False
        processed = 0

        for i, image in enumerate(pdf_images):
            if self._cancelled:
                return

            # Block here if paused, until resume or cancel
            self._pause_event.wait()
            if self._cancelled:
                return

            if i < p_from_actual:
                continue
            if i > p_to_actual:
                break

            processed += 1
            self.progress.emit(processed, pages_to_process)

            result = self.layout_engine.get_single_layout(image)
            result = self.ocr_engine.get_all_text(result)
            result = self.translator.translate_all(result, self.from_lang, self.to_lang)
            result = self.font_engine.get_all_fonts_by_lang(result, self.to_lang)

            output_path = output_dir / f"{i:03}.pdf"
            if not reached_references:
                img, reached_references = self._translate_one_page(
                    image=image,
                    result=result,
                    reached_references=reached_references,
                )

                # Emit preview image
                preview_img = img
                if side_by_side:
                    # Create side-by-side preview
                    h1, w1 = np.array(image).shape[:2]
                    h2, w2 = img.shape[:2]
                    h = max(h1, h2)
                    combined = np.ones((h, w1 + w2, 3), dtype=np.uint8) * 255
                    combined[:h1, :w1] = np.array(image)
                    combined[:h2, w1:w1+w2] = img
                    preview_img = combined

                qimg = self._numpy_to_qimage(preview_img)
                self.page_done.emit(processed - 1, qimg)

                if side_by_side:
                    fig, ax = plt.subplots(1, 2, figsize=(20, 14))
                    ax[0].imshow(image)
                    ax[1].imshow(img)
                    ax[0].axis("off")
                    ax[1].axis("off")
                else:
                    fig, ax = plt.subplots(1, 1, figsize=(10, 14))
                    ax.imshow(img)
                    ax.axis("off")
                plt.tight_layout()
                plt.savefig(output_path, format="pdf", dpi=self.DPI)
                plt.close(fig)
            else:
                (
                    image.convert("RGB")
                    .resize((int(1400 / image.size[1] * image.size[0]), 1400))
                    .save(output_path, format="pdf")
                )

            pdf_files.append(str(output_path))

        # Merge all pages
        output_pdf = str(output_dir / "translated.pdf")
        self._merge_pdfs(pdf_files, output_pdf)
        self.finished.emit(output_pdf)

    def _translate_one_page(
        self,
        image,
        result,
        reached_references: bool,
    ) -> Tuple[np.ndarray, bool]:
        img = np.array(image, dtype=np.uint8)
        for line in result:
            if line.type in ["text", "list"]:
                if line.text and line.translated_text:
                    height = line.bbox[3] - line.bbox[1]
                    width = line.bbox[2] - line.bbox[0]

                    font_size = line.font['size']
                    ygain = line.font['ygain']
                    fnt = ImageFont.truetype(line.font['path'], font_size)

                    # Estimate average char width from actual font metrics
                    sample = "测试Test123"
                    avg_char_width = fnt.getlength(sample) / len(sample)
                    if avg_char_width < 1:
                        avg_char_width = font_size / 2.0

                    for _ in range(10):
                        chars_per_line = int(width / avg_char_width) - 1
                        if chars_per_line < 5:
                            break
                        processed_text = fw_fill(
                            line.translated_text,
                            width=chars_per_line,
                        )
                        num_lines = processed_text.count('\n') + 1
                        needed_height = num_lines * ygain
                        if needed_height <= height:
                            break
                        font_size -= 1
                        ygain = max(ygain - 2, 10)
                        fnt = ImageFont.truetype(line.font['path'], font_size)

                    processed_text = fw_fill(
                        line.translated_text,
                        width=int(width / avg_char_width) - 1,
                    )

                    new_block = Image.new("RGB", (width, height), color=(255, 255, 255))
                    draw = ImageDraw.Draw(new_block)
                    draw_text(draw, processed_text, fnt, font_size, width, ygain)

                    new_block = np.array(new_block)
                    img[
                        int(line.bbox[1]): int(line.bbox[3]),
                        int(line.bbox[0]): int(line.bbox[2]),
                    ] = new_block

            elif line.type in ("formula", "equation"):
                pass

            elif line.type == "title":
                title = line.text
                if title and (title.lower() == "references" or title.lower() == "reference"):
                    reached_references = True

            else:
                pass

        return img, reached_references

    @staticmethod
    def _merge_pdfs(pdf_files: List[str], output_path: str):
        pdf_merger = PyPDF2.PdfMerger()
        for pdf_file in sorted(pdf_files):
            pdf_merger.append(pdf_file)
        pdf_merger.write(output_path)

    @staticmethod
    def _numpy_to_qimage(arr: np.ndarray) -> QImage:
        """Convert a numpy RGB array to QImage."""
        h, w, ch = arr.shape
        if ch == 3:
            qimg = QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        else:
            qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGBA8888)
        return qimg.copy()
