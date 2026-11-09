"""BLE 機器を電波の強い順に一覧する診断用スクリプト (muselsl list が Muse を見つけないとき用)。

muselsl は「名前に 'Muse' を含む」機器だけを残すので、名前が取れない/違うと見落とす。
ここでは名前・広告の local_name・サービス UUID をすべて出し、Interaxon の
サービス (fe8d) や 'muse' を含むものに印を付ける。Terminal.app 経由で実行すること。

  python tools/ble_scan.py [--seconds 15] [--top 25]
  python tools/ble_scan.py --watch 90    # 90 秒見張り、Muse らしい機器が出た瞬間に表示
"""
from __future__ import annotations

import argparse
import asyncio
import time

from bleak import BleakScanner

INTERAXON = "0000fe8d-0000-1000-8000-00805f9b34fb"


async def scan(seconds: float, top: int) -> None:
    found = await BleakScanner.discover(timeout=seconds, return_adv=True)
    rows = []
    for addr, (dev, adv) in found.items():
        names = {n for n in (dev.name, adv.local_name) if n}
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        mark = ""
        if any("muse" in n.lower() for n in names) or INTERAXON in uuids:
            mark = "★"
        rows.append((adv.rssi, mark, addr, " / ".join(sorted(names)) or "(名前なし)", uuids,
                     sorted(adv.manufacturer_data.keys())))
    rows.sort(key=lambda r: (r[1] != "★", -r[0]))
    print("検出 %d 台。★ = Muse らしい機器 (名前に muse / Interaxon のサービス)" % len(rows))
    for rssi, mark, addr, name, uuids, mfr in rows[:top]:
        print("%2s RSSI %4d  %s  %-28s  uuids=%s  mfr=%s" % (
            mark, rssi, addr, name, ",".join(u[4:8] for u in uuids) or "-", mfr or "-"))
    if not any(r[1] for r in rows):
        print("Muse らしい機器はありません。")


async def watch(seconds: float) -> None:
    seen: dict = {}
    t0 = time.time()
    names_seen: set = set()

    def cb(dev, adv) -> None:
        names = {n for n in (dev.name, adv.local_name) if n}
        names_seen.update(names)
        uuids = [u.lower() for u in (adv.service_uuids or [])]
        if (any("muse" in n.lower() for n in names) or INTERAXON in uuids) and dev.address not in seen:
            seen[dev.address] = names
            print("[%5.1fs] ★ 発見: %s  %s  RSSI %d" % (time.time() - t0, " / ".join(sorted(names)) or "(名前なし)",
                                                    dev.address, adv.rssi), flush=True)

    print("見張り開始 (%.0f 秒)。この間に Muse の電源を入れ直してください。" % seconds, flush=True)
    async with BleakScanner(detection_callback=cb):
        await asyncio.sleep(seconds)
    print("見張り終了。Muse らしい機器: %d 台。名前が取れた機器: %s" % (len(seen), sorted(names_seen)[:40]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--watch", type=float, default=0.0, help="秒。指定すると見張りモード")
    a = ap.parse_args()
    if a.watch > 0:
        asyncio.run(watch(a.watch))
    else:
        asyncio.run(scan(a.seconds, a.top))


if __name__ == "__main__":
    main()
