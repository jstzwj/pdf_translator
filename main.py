import sys
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtCore import Qt

from utils import load_config
from modules import load_translator, load_layout_engine, load_ocr_engine, load_font_engine
from gui.main_window import MainWindow


def main():
    app = QApplication(sys.argv)

    # Load config and initialize engines
    try:
        cfg = load_config('config.yaml', 'config.dev.yaml')
        translator = load_translator(cfg['translator'])
        layout_engine = load_layout_engine(cfg['layout'])
        ocr_engine = load_ocr_engine(cfg['ocr'])
        font_engine = load_font_engine(cfg['font'])
    except Exception as e:
        QMessageBox.critical(None, "初始化失败", f"加载引擎失败:\n{e}")
        sys.exit(1)

    window = MainWindow(translator, layout_engine, ocr_engine, font_engine)
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
