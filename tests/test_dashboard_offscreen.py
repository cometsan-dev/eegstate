"""GUI を offscreen で組み立て、シミュレータを早送りで流してスクリーンショットを撮る。

QT_QPA_PLATFORM=offscreen python tests/test_dashboard_offscreen.py out.png [calib.json]
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt6 import QtWidgets  # noqa: E402

from eegstate.dashboard import Dashboard  # noqa: E402
from eegstate.processing import Calibration, Config, StateEngine  # noqa: E402
from eegstate.sources import SimSource  # noqa: E402


def main(out_png: str, calib_path: str = None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    src = SimSource(seed=3, realtime=False)
    src.start()
    calib = Calibration.load(calib_path) if calib_path else Calibration()
    if calib.model_path and not Path(calib.model_path).is_absolute():
        calib.model_path = str(Path(calib_path).parent / calib.model_path)
    engine = StateEngine(Config(), calib)
    win = Dashboard(src, engine, title="test")
    win.timer_data.stop()  # 手動で流す
    win.show()

    def feed(seconds):
        n = int(seconds * src.fs)
        while n > 0:
            k = min(12, n)
            x, ts = src.read(k)
            engine.process(x, ts)
            n -= k

    feed(30)
    src.set_state("focus")
    feed(20)
    src.jaw(0.6)
    feed(2)
    src.double_blink()
    feed(2)
    src.bad_channels.add(3)
    feed(2)
    win._refresh()
    app.processEvents()
    win._refresh()
    app.processEvents()
    pix = win.grab()
    pix.save(out_png)
    s = engine.snapshot()
    print("state", s.state, "mode", s.mode, "proba", s.proba, "quality", s.quality,
          "events", [n for _, n in s.events])
    print("label:", win.lbl_state.text(), "| status:", win.lbl_status.text()[:80])
    assert s.state in ("FOCUS", "NEUTRAL", "RELAX")
    assert s.quality[3] == 2
    assert any(n == "jaw" for _, n in s.events)
    assert any(n == "double_blink" for _, n in s.events)
    print("saved", out_png)
    win.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
