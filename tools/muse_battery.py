"""Muse のバッテリー残量を読む (G7 の開始/終了時に使う)。

Muse は 1 台にしか繋がらないので、`muselsl stream` を止めた状態で実行すること。
制御チャンネルの状態応答 ("bp") とテレメトリ (battery) の両方を待つ。

  python tools/muse_battery.py [--name Muse-XXXX] [--address UUID] [--log logs/battery.jsonl]
"""
from __future__ import annotations

import argparse
import json
import re
import time

from muselsl import backends
from muselsl.muse import Muse
from muselsl.stream import find_muse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--address")
    ap.add_argument("--wait", type=float, default=12.0)
    ap.add_argument("--log", help="結果を追記する JSONL")
    ap.add_argument("--label", default="", help="ログに残すラベル (例: G7開始)")
    a = ap.parse_args()

    address, name = a.address, a.name
    if not address:
        m = find_muse(a.name, "bleak")
        if not m:
            print("Muse が見つかりません (電源・LED 点滅・他の機器との接続を確認)")
            return 1
        address, name = m["address"], m["name"]

    res: dict = {}

    def on_control(msg: str) -> None:
        mm = re.search(r'"bp"\s*:\s*([\d.]+)', msg or "")
        if mm:
            res["control_bp"] = float(mm.group(1))

    def on_tel(ts, battery, fuel_gauge, adc_volt, temperature) -> None:
        res["telemetry_battery"] = round(float(battery), 1)
        res["fuel_gauge"] = fuel_gauge

    muse = Muse(address, callback_control=on_control, callback_telemetry=on_tel, backend="bleak", name=name)
    if not muse.connect(retries=2):
        print("接続に失敗しました")
        return 1
    try:
        muse.ask_control()
        muse.start()
        t_end = time.time() + a.wait
        while time.time() < t_end and not ("control_bp" in res and "telemetry_battery" in res):
            backends.sleep(0.5)
            if "control_bp" not in res:
                muse.ask_control()
    finally:
        try:
            muse.stop()
        finally:
            muse.disconnect()

    rec = {"wall": time.time(), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": a.label,
           "name": name, "address": address, **res}
    print("バッテリー: 制御応答 %s %% / テレメトリ %s %%" % (res.get("control_bp", "?"), res.get("telemetry_battery", "?")))
    if a.log:
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return 0 if res else 2


if __name__ == "__main__":
    raise SystemExit(main())
