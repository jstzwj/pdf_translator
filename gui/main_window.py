import os
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QPixmap, QImage
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame,
    QPushButton, QLabel, QComboBox, QSpinBox, QCheckBox,
    QProgressBar, QFileDialog, QScrollArea, QMessageBox,
    QLineEdit,
)

from gui.worker import TranslateWorker


class MainWindow(QMainWindow):
    def __init__(self, translator, layout_engine, ocr_engine, font_engine):
        super().__init__()
        self.translator = translator
        self.layout_engine = layout_engine
        self.ocr_engine = ocr_engine
        self.font_engine = font_engine

        self.pdf_path = None
        self.worker = None
        self.translated_pdf_path = None
        self.preview_images = []
        self.current_page = 0

        self.setWindowTitle("PDF Translator")
        self.setMinimumSize(1100, 700)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # === Left Panel ===
        left_frame = QFrame()
        left_frame.setFixedWidth(260)
        left_layout = QVBoxLayout(left_frame)
        left_layout.setSpacing(10)

        # File selector
        left_layout.addWidget(QLabel("PDF 文件"))
        self.file_btn = QPushButton("选择 PDF")
        self.file_btn.clicked.connect(self._select_file)
        left_layout.addWidget(self.file_btn)
        self.file_label = QLabel("未选择文件")
        self.file_label.setWordWrap(True)
        self.file_label.setStyleSheet("color: gray;")
        left_layout.addWidget(self.file_label)

        left_layout.addSpacing(10)

        # Language selectors
        langs = self.translator.get_languages() if hasattr(self.translator, 'get_languages') else ["English", "Chinese"]

        left_layout.addWidget(QLabel("源语言"))
        self.from_lang_combo = QComboBox()
        self.from_lang_combo.addItems(langs)
        self.from_lang_combo.setCurrentText("English")
        left_layout.addWidget(self.from_lang_combo)

        left_layout.addWidget(QLabel("目标语言"))
        self.to_lang_combo = QComboBox()
        self.to_lang_combo.addItems(langs)
        self.to_lang_combo.setCurrentText("Chinese")
        left_layout.addWidget(self.to_lang_combo)

        left_layout.addSpacing(10)

        # Page range
        left_layout.addWidget(QLabel("页码范围 (0=全部)"))
        page_layout = QHBoxLayout()
        self.from_page_edit = QLineEdit("0")
        self.from_page_edit.setPlaceholderText("起始页")
        self.from_page_edit.setFixedWidth(60)
        page_layout.addWidget(self.from_page_edit)
        page_layout.addWidget(QLabel("-"))
        self.to_page_edit = QLineEdit("0")
        self.to_page_edit.setPlaceholderText("结束页")
        self.to_page_edit.setFixedWidth(60)
        page_layout.addWidget(self.to_page_edit)
        left_layout.addLayout(page_layout)

        left_layout.addSpacing(5)

        # Side-by-side checkbox
        self.side_by_side_cb = QCheckBox("并排显示")
        self.side_by_side_cb.setChecked(False)
        left_layout.addWidget(self.side_by_side_cb)

        left_layout.addSpacing(10)

        # Translate button
        self.translate_btn = QPushButton("开始翻译")
        self.translate_btn.setEnabled(False)
        self.translate_btn.setMinimumHeight(36)
        self.translate_btn.setStyleSheet("QPushButton { font-size: 14px; }")
        self.translate_btn.clicked.connect(self._start_translation)
        left_layout.addWidget(self.translate_btn)

        # Pause button
        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setEnabled(False)
        self.pause_btn.setMinimumHeight(30)
        self.pause_btn.clicked.connect(self._toggle_pause)
        left_layout.addWidget(self.pause_btn)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        left_layout.addWidget(self.progress_bar)

        # Status label
        self.status_label = QLabel("就绪")
        self.status_label.setWordWrap(True)
        left_layout.addWidget(self.status_label)

        left_layout.addSpacing(10)

        # Save button
        self.save_btn = QPushButton("保存翻译后 PDF")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_pdf)
        left_layout.addWidget(self.save_btn)

        left_layout.addStretch()

        # === Right Panel ===
        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Scroll area for PDF preview
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.preview_label = QLabel("翻译后的 PDF 将在此处预览")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("color: gray; font-size: 16px;")
        self.scroll_area.setWidget(self.preview_label)

        right_layout.addWidget(self.scroll_area, 1)

        # Page navigation
        nav_layout = QHBoxLayout()
        nav_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prev_btn = QPushButton("上一页")
        self.prev_btn.setEnabled(False)
        self.prev_btn.clicked.connect(self._prev_page)
        nav_layout.addWidget(self.prev_btn)

        self.page_info_label = QLabel("")
        nav_layout.addWidget(self.page_info_label)

        self.next_btn = QPushButton("下一页")
        self.next_btn.setEnabled(False)
        self.next_btn.clicked.connect(self._next_page)
        nav_layout.addWidget(self.next_btn)

        right_layout.addLayout(nav_layout)

        # Add panels to main layout
        main_layout.addWidget(left_frame)
        main_layout.addWidget(right_frame, 1)

    def _select_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 PDF 文件", "", "PDF Files (*.pdf)"
        )
        if path:
            self.pdf_path = path
            self.file_label.setText(os.path.basename(path))
            self.file_label.setStyleSheet("color: #333;")
            self.translate_btn.setEnabled(True)
            self.save_btn.setEnabled(False)
            self.preview_images.clear()
            self.current_page = 0
            self.preview_label.setText("已选择文件，点击「开始翻译」")
            self.page_info_label.setText("")

    def _start_translation(self):
        if not self.pdf_path or self.worker is not None:
            return

        self.translate_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("暂停")
        self.file_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.preview_images.clear()
        self.current_page = 0
        self.status_label.setText("正在初始化...")

        self.worker = TranslateWorker(
            pdf_path=self.pdf_path,
            layout_engine=self.layout_engine,
            ocr_engine=self.ocr_engine,
            translator=self.translator,
            font_engine=self.font_engine,
            from_lang=self.from_lang_combo.currentText(),
            to_lang=self.to_lang_combo.currentText(),
            p_from=int(self.from_page_edit.text() or 0),
            p_to=int(self.to_page_edit.text() or 0),
            side_by_side=self.side_by_side_cb.isChecked(),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.page_done.connect(self._on_page_done)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_progress(self, current, total):
        pct = int(current / total * 100) if total > 0 else 0
        self.progress_bar.setValue(pct)
        self.status_label.setText(f"正在翻译第 {current}/{total} 页...")

    def _on_page_done(self, page_index, qimage):
        self.preview_images.append(qimage)
        # Show latest page
        self.current_page = len(self.preview_images) - 1
        self._show_page(self.current_page)

    def _on_finished(self, pdf_path):
        self.translated_pdf_path = pdf_path
        self.translate_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.file_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText("翻译完成！")
        self.worker = None

    def _on_error(self, msg):
        self.translate_btn.setEnabled(True)
        self.pause_btn.setEnabled(False)
        self.file_btn.setEnabled(True)
        self.status_label.setText(f"错误: {msg}")
        self.worker = None
        QMessageBox.critical(self, "翻译错误", msg)

    def _show_page(self, index):
        if not self.preview_images or index < 0 or index >= len(self.preview_images):
            return

        qimg = self.preview_images[index]
        pixmap = QPixmap.fromImage(qimg)

        # Scale to fit the scroll area viewport
        viewport = self.scroll_area.viewport()
        max_w = viewport.width() - 20
        max_h = viewport.height() - 20
        if pixmap.width() > max_w or pixmap.height() > max_h:
            pixmap = pixmap.scaled(
                max_w, max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

        self.preview_label.setPixmap(pixmap)
        self.preview_label.setStyleSheet("")
        self.page_info_label.setText(f"{index + 1} / {len(self.preview_images)}")

        self.prev_btn.setEnabled(index > 0)
        self.next_btn.setEnabled(index < len(self.preview_images) - 1)

    def _prev_page(self):
        if self.current_page > 0:
            self.current_page -= 1
            self._show_page(self.current_page)

    def _next_page(self):
        if self.current_page < len(self.preview_images) - 1:
            self.current_page += 1
            self._show_page(self.current_page)

    def _toggle_pause(self):
        if self.worker is None:
            return
        if self.worker.is_paused:
            self.worker.resume()
            self.pause_btn.setText("暂停")
            self.status_label.setText("继续翻译中...")
        else:
            self.worker.pause()
            self.pause_btn.setText("继续")
            self.status_label.setText("已暂停")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Re-scale preview to match new viewport size
        if self.preview_images:
            self._show_page(self.current_page)

    def _save_pdf(self):
        if not self.translated_pdf_path:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存翻译后的 PDF", "translated.pdf", "PDF Files (*.pdf)"
        )
        if path:
            import shutil
            shutil.copy2(self.translated_pdf_path, path)
            self.status_label.setText(f"已保存到: {os.path.basename(path)}")

    def closeEvent(self, event):
        if self.worker is not None:
            self.worker.cancel()
            if not self.worker.wait(5000):
                self.worker.terminate()
                self.worker.wait()
            self.worker = None
        event.accept()
