"""画面の上 (ゲームの上) に、クリックを素通りするお知らせを数秒出す。遊んでいる人に知らせる用。

  python tools/notify_overlay.py "完成しました" --sub "詳しくは Claude の画面で" --seconds 12
"""
from __future__ import annotations

import argparse
import sys

from PyQt6 import QtCore, QtGui, QtWidgets


class Toast(QtWidgets.QWidget):
    def __init__(self, title: str, sub: str):
        super().__init__(None, QtCore.Qt.WindowType.Tool | QtCore.Qt.WindowType.FramelessWindowHint
                         | QtCore.Qt.WindowType.WindowStaysOnTopHint | QtCore.Qt.WindowType.WindowDoesNotAcceptFocus
                         | QtCore.Qt.WindowType.WindowTransparentForInput)
        for a in ("WA_TranslucentBackground", "WA_ShowWithoutActivating"):
            self.setAttribute(getattr(QtCore.Qt.WidgetAttribute, a), True)
        self.title, self.sub = title, sub
        self.setFixedSize(620, 110 if sub else 70)
        scr = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.move(scr.x() + (scr.width() - self.width()) // 2, scr.y() + 40)

    def paintEvent(self, ev) -> None:  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor("#a78bfa"), 2))
        p.setBrush(QtGui.QColor(15, 15, 25, 215))
        p.drawRoundedRect(1, 1, self.width() - 2, self.height() - 2, 14, 14)
        f = p.font(); f.setPointSize(15); f.setBold(True); p.setFont(f)
        p.setPen(QtGui.QColor("#ffffff"))
        p.drawText(QtCore.QRectF(20, 12, self.width() - 40, 34), self.title)
        if self.sub:
            f.setPointSize(10); f.setBold(False); p.setFont(f)
            p.setPen(QtGui.QColor("#d1d5db"))
            p.drawText(QtCore.QRectF(20, 50, self.width() - 40, 52),
                       QtCore.Qt.TextFlag.TextWordWrap, self.sub)
        p.end()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("--sub", default="")
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv[:1])
    t = Toast(a.title, a.sub)
    t.show()
    QtCore.QTimer.singleShot(int(a.seconds * 1000), app.quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
