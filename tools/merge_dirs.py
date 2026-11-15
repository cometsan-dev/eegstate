"""direction_cues.py の録音を何回分かつなげて、1 つの録音として解析・学習できるようにする (サンプル数を増やす)。

  python tools/merge_dirs.py --person wai                       # data/dir_*_wai_* を全部つなぐ → data/dir_all_wai_*
  python tools/merge_dirs.py data/dir_A_wai data/dir_B_wai --out data/dir_all_wai

元の録音はそのまま残す (コピーしてつなぐだけ)。
ブロックの番号は録音ごとにずらす (1 回目 0〜3、2 回目 4〜7 …)。解析はブロックをまたいで答え合わせするので、
別の録音 (着け直し・時間がたった) をまたいで当たるかも見ることになる。
つないだ所はフィルタの端の影響が出るが、録音の最初と最後は合図の無い待ち時間なので試行にはかからない。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def sessions_of(person: str) -> list:
    out = []
    for p in sorted((ROOT / "data").glob("dir_*_%s_eeg.csv" % person)):
        prefix = str(p)[: -len("_eeg.csv")]
        if re.search(r"dir_\d{8}_\d{4}_%s$" % re.escape(person), prefix):   # つないだもの (dir_all_...) は入れない
            out.append(prefix)
    return out


def merge(prefixes: list, out: str) -> dict:
    out_p = Path(out)
    head = None
    n_eeg = n_imu = n_ev = 0
    block_off = 0
    with open(str(out_p) + "_eeg.csv", "w", encoding="utf-8", newline="") as fe, \
            open(str(out_p) + "_imu.csv", "w", encoding="utf-8", newline="") as fi, \
            open(str(out_p) + "_events.jsonl", "w", encoding="utf-8") as fv:
        fi.write("wall,kind,x,y,z\n")
        last_wall = -1.0
        for k, pre in enumerate(prefixes):
            with open(pre + "_eeg.csv", encoding="utf-8") as f:
                h = f.readline().strip()
                if head is None:
                    head = h
                    fe.write(head + "\n")
                elif h != head:
                    raise SystemExit("列が違う録音はつなげません: %s (%s / %s)" % (pre, h, head))
                for line in f:
                    if line.strip():
                        w = float(line.split(",", 1)[0])
                        if w <= last_wall:
                            raise SystemExit("時刻が戻っています。古い順に並べてください: %s" % pre)
                        fe.write(line if line.endswith("\n") else line + "\n")
                        n_eeg += 1
                last_wall = w
            imu = Path(pre + "_imu.csv")
            if imu.exists():
                with open(imu, encoding="utf-8") as f:
                    f.readline()
                    for line in f:
                        if line.strip():
                            fi.write(line if line.endswith("\n") else line + "\n")
                            n_imu += 1
            blocks = []
            for line in open(pre + "_events.jsonl", encoding="utf-8"):
                if not line.strip():
                    continue
                e = json.loads(line)
                if "block" in e:
                    blocks.append(int(e["block"]))
                    e["block"] = int(e["block"]) + block_off
                e["session"] = k
                e["source"] = Path(pre).name
                fv.write(json.dumps(e, ensure_ascii=False) + "\n")
                n_ev += 1
            block_off += (max(blocks) + 1) if blocks else 1
    info = {"out": "data/" + out_p.name, "sessions": [Path(p).name for p in prefixes], "blocks": block_off,
            "eeg_rows": n_eeg, "imu_rows": n_imu, "events": n_ev}
    (Path(str(out_p) + "_merged.json")).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="*", help="つなぐ録音 (data/dir_<日時>_<名前>、古い順)")
    ap.add_argument("--person", default="", help="この名前の録音を全部つなぐ")
    ap.add_argument("--out", default="", help="出力 (既定: data/dir_all_<名前>)")
    a = ap.parse_args()
    prefixes = [str(Path(p)) for p in a.prefixes] or (sessions_of(a.person) if a.person else [])
    if len(prefixes) < 1:
        print("つなぐ録音がありません"); return 1
    out = a.out or str(ROOT / "data" / ("dir_all_%s" % (a.person or "merged")))
    info = merge(prefixes, out)
    print("つないだ録音 %d 回分 → %s  (ブロック %d、EEG %d 行)" % (len(prefixes), info["out"], info["blocks"], info["eeg_rows"]))
    for s in info["sessions"]:
        print("  ", s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
