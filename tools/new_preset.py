"""新しい人のプリセットを作る (data/presets/<名前>.json)。

Muse 本体の性質 (ジャイロの向き・軸・下限/上限/倍率・噛みしめの閾値・各機能の ON/OFF) は元のプリセットから引き継ぎ、
人ごとに違うもの (集中ゲージの較正・方向の学習に使う録音) は空にする。

  python tools/new_preset.py hoge --from sato --person "hoge (友達)"
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PERSONAL = ("focus_rest", "focus_focus", "focus_d")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="名前タグ (ファイル名に使う。英数字)")
    ap.add_argument("--from", dest="base", default="sato", help="引き継ぐ元のプリセット")
    ap.add_argument("--person", default="", help="説明 (例: 'hoge (sato の友達)')")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "presets"))
    ap.add_argument("--force", action="store_true", help="同じ名前があっても上書きする")
    a = ap.parse_args()
    out = Path(a.out_dir) / ("%s.json" % a.name)
    if out.exists() and not a.force:
        print("もうあります:", out); return 1
    base = json.loads((ROOT / "data" / "presets" / ("%s.json" % a.base)).read_text(encoding="utf-8"))
    s = dict(base["settings"])
    for k in PERSONAL:
        s[k] = None
    preset = {
        "name": a.name,
        "person": a.person or a.name,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "device": base.get("device", ""),
        "notes": [
            "%s のプリセットから Muse 本体の設定 (ジャイロの向き・閾値など) だけ引き継いだ" % a.base,
            "集中ゲージは未較正 (gyro_look.py の g か --calib-focus-after で較正する)",
            "方向の学習は無し (direction_cues.py --person %s で録ってから dir_model に入れる)" % a.name,
        ],
        "dir_model": None,
        "use_dir_model": False,
        "settings": s,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preset, ensure_ascii=False, indent=1), encoding="utf-8")
    print("作りました:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
