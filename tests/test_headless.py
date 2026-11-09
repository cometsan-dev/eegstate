"""シミュレータで検出器が反応するかの確認 (python tests/test_headless.py)。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from eegstate.processing import Config, StateEngine  # noqa: E402
from eegstate.sources import SimSource  # noqa: E402


def run(seed=0, verbose=True):
    src = SimSource(seed=seed, realtime=False)
    src.natural_blinks = False
    src.start()
    eng = StateEngine(Config())
    chunk = 12
    fs = int(src.fs)
    schedule = {
        25.0: lambda: setattr(src, "eyes_closed", True),
        31.0: lambda: setattr(src, "eyes_closed", False),
        36.0: lambda: src.jaw(0.6),
        39.0: lambda: src.double_blink(),
        42.0: lambda: src.blink(),
        45.0: lambda: src.set_state("focus"),
        70.0: lambda: src.set_state("relax"),
        95.0: lambda: src.bad_channels.add(1),
    }
    fired = set()
    log = []
    t = 0.0
    while t < 105.0:
        for st, fn in schedule.items():
            if st not in fired and t >= st:
                fn(); fired.add(st)
        x, ts = src.read(chunk)
        eng.process(x, ts)
        t = ts[-1]
        if int(t * 10) % 50 == 0 and abs(t * 10 - round(t * 10)) < 1e-6:
            s = eng.snapshot()
            log.append((round(t, 1), s.state, s.candidate, round(s.engagement_z, 2), round(s.alpha_ratio_z, 2),
                        s.eyes_closed, s.jaw_active, s.quality))
    s = eng.snapshot()
    if verbose:
        for row in log:
            print(row)
        print("events:", [(round(a, 1), b) for a, b in list(eng.events)])
        print("counts:", s.counts)
    ev = [b for _, b in eng.events]
    assert "eyes_closed" in ev, "eyes closed not detected"
    assert "eyes_open" in ev, "eyes open not detected"
    assert ev.count("jaw") >= 1, "jaw not detected"
    assert ev.count("blink") >= 3, "blinks not detected: %s" % ev
    assert "double_blink" in ev, "double blink not detected"
    assert "state:FOCUS" in ev, "focus not reached"
    assert "state:RELAX" in ev, "relax not reached"
    assert s.quality[1] == 2, "bad channel not flagged: %s" % s.quality
    print("OK seed", seed)


if __name__ == "__main__":
    run(verbose="-q" not in sys.argv)
