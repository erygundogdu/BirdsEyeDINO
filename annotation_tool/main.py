import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

def main():
    app = QApplication(sys.argv)
    from gui.main_window import MainWindow

    app.setApplicationName("DINO Annotator")
    app.setStyle("Fusion")
    app.setStyleSheet((Path(__file__).parent / "gui/style.qss").read_text(encoding="utf-8"))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
