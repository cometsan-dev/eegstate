"""マイクラの入力 (W/A/S/D/ジャンプ/左クリック) を教師にして、脳波を学び続ける部品 (neuro_play.py から使う)。Qt を使わない。

  特徴   : 直近 2 秒の 4 電極 × 帯域 (θ 4-8 / α 8-13 / β1 13-20 / β2 20-30 Hz) の log パワー = 16 個。
           20〜30 Hz より上は筋電が多いので使わない。
  学習器 : 操作ごとに 1 つずつ、ロジスティック回帰 (押している / いない)。裏のスレッドで毎秒 40 回、
           「直近 20 分の記憶」から、新しいものほど選ばれやすく、押した/押してないを半々にして 1 歩ずつ重みを直し続ける。
           0.25 秒ごとの窓は、今の重みで当てて (推論) から答え合わせし、記憶に足す。
           特徴の平均・ばらつきもゆっくり追いかける (電極の当たり方が変わっていくので)。
  答え合わせ (正直に):
    - 当てるのは「30 秒以上前に保存した重み」で。直前に学んだほぼ同じ窓で当てても意味がないので。
    - 比べる相手 (偶然): 同じ作りの学習器に「3 分前の正解」を教えたもの。押し方の癖 (長く押す・よく押す) と
      脳波のゆっくりした変化は同じだけ持っているので、これより当たって初めて脳波に手がかりがある。
    - 正解率はバランス正解率 (押している時の正解率と、押していない時の正解率の平均)。でたらめなら 50%。
  学習にはゲーム中の窓をすべて使う。「正直」「偶然」の正解率は、まばたき・噛みしめ・頭の動きの無い窓 (clean) だけで数える。
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy import signal

CH = ["TP9", "AF7", "AF8", "TP10"]
BANDS = [("θ", 4.0, 8.0), ("α", 8.0, 13.0), ("β1", 13.0, 20.0), ("β2", 20.0, 30.0)]
WIN_S = 2.0          # 特徴を作る窓
HOP_S = 0.25         # 何秒ごとに学ぶか


@dataclass(frozen=True)
class Action:
    key: str          # 表示・保存用の名前 (W A S D Space LMB)
    name: str         # 日本語
    mac_code: Optional[int]   # mouse_delta / win_compat に渡す Mac の仮想キーコード (LMB は None)
    group: str        # 同じ group の中では 1 つだけ押す (前後・左右)


ACTIONS = [
    Action("W", "前", 13, "fb"), Action("S", "後ろ", 1, "fb"),
    Action("A", "左", 0, "lr"), Action("D", "右", 2, "lr"),
    Action("Space", "ジャンプ", 49, "jump"), Action("LMB", "壊す", None, "attack"),
]
ACTION_BY_KEY = {a.key: a for a in ACTIONS}


def feature_names(chans: List[str]) -> List[str]:
    return ["%s_%s" % (c, b[0]) for b in BANDS for c in chans]


class FeatureMaker:
    """生データの窓 (n, 4) → 特徴。窓の端の影響を避けるため 4 秒取ってフィルタし、最後の 2 秒を使う。"""

    def __init__(self, fs: float, chans: List[str], notch: float = 50.0):
        self.fs = fs
        self.idx = [CH.index(c) for c in chans]
        self.sos_n = signal.tf2sos(*signal.iirnotch(notch, 30.0, fs=fs))
        self.sos_bp = signal.butter(4, (1.0, 45.0), btype="bandpass", fs=fs, output="sos")
        self.n_win = int(fs * WIN_S)

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        """特徴を返す。self.bad に、この窓で接触不良だった電極 (chans の順の bool) が入る。"""
        r = raw[:, self.idx]
        x = r - np.median(r, axis=0)
        x = signal.sosfiltfilt(self.sos_bp, signal.sosfiltfilt(self.sos_n, x, axis=0), axis=0)
        seg = x[-self.n_win:]
        self.level = contact_level(r[-self.n_win:], seg)
        self.bad = self.level != 0                    # 緑 (良) 以外は使わない
        f, p = signal.welch(seg, fs=self.fs, nperseg=int(self.fs), axis=0)
        return np.concatenate([np.log10(p[(f >= lo) & (f < hi)].mean(axis=0) + 1e-12) for _, lo, hi in BANDS])

    def feature_mask(self) -> np.ndarray:
        """使ってよい特徴 (緑 (接触良好) でない電極の特徴は False)。"""
        return np.tile(~self.bad, len(BANDS))


OK_STD_UV = 60.0       # 1〜45 Hz のばらつきがこれ以下なら 緑 (良)。mc_inputs.Detectors と同じ基準
BAD_STD_UV = 150.0     # これより大きいと 赤 (不良)。その間は 黄 (可)
RAIL_UV = 900.0        # 生の値がこれを超える (振り切れ) 割合が 5% を超えたら 赤


def contact_level(raw: np.ndarray, filtered: np.ndarray) -> np.ndarray:
    """窓 (n, ch) の電極ごとの接触: 0 緑 (良) / 1 黄 (可) / 2 赤 (不良)。raw は生の値、filtered は 1〜45 Hz。"""
    sd = filtered.std(axis=0)
    rail = np.mean(np.abs(raw) > RAIL_UV, axis=0) > 0.05
    return np.where(rail | (sd > BAD_STD_UV), 2, np.where(sd > OK_STD_UV, 1, 0))


def bad_channels(raw: np.ndarray, filtered: np.ndarray) -> np.ndarray:
    """学習に使わない電極 (緑以外)。"""
    return contact_level(raw, filtered) != 0


class RunningScaler:
    """平均とばらつきを指数移動平均で追う (最初の n_warm 個は普通の平均)。"""

    def __init__(self, n: int, tau: float = 2400.0, n_warm: int = 200):
        self.mean = np.zeros(n); self.var = np.ones(n); self.k = np.zeros(n)
        self.tau, self.n_warm = tau, n_warm

    def update(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        """mask が False の特徴 (接触不良の電極) は更新しない。"""
        m = np.ones(len(x), bool) if mask is None else mask
        self.k = self.k + m
        a = np.where(self.k < self.n_warm, 1.0 / np.maximum(self.k, 1), 1.0 / self.tau) * m
        d = x - self.mean
        first = m & (self.k == 1)
        self.mean = np.where(first, x, self.mean + a * d)
        self.var = np.where(first, 1.0, np.where(m, (1 - a) * (self.var + a * d * d), self.var))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.sqrt(self.var + 1e-6)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Rolling:
    """直近 n 個の (正解, 予測) からバランス正解率。"""

    def __init__(self, n: int = 1200):
        self.q = deque(maxlen=n)

    def add(self, y: int, pred: int) -> None:
        self.q.append((y, pred))

    def stats(self) -> tuple:
        if not self.q:
            return float("nan"), 0, 0
        a = np.array(self.q)
        pos, neg = a[a[:, 0] == 1], a[a[:, 0] == 0]
        if len(pos) < 5 or len(neg) < 5:
            return float("nan"), len(pos), len(neg)
        return 0.5 * (pos[:, 1].mean() + 1 - neg[:, 1].mean()), len(pos), len(neg)


class OnlineLearner:
    """学習は裏のスレッド (start()) で回し続け、observe() は窓ごとに「推論 → 答え合わせ → 記憶に足す」をする。

    正解率は 3 種類 (どれもバランス正解率、でたらめ 50%):
      今   : 今の重みで、学ぶ前に当てた結果 (直近 2 分)。ゲーム中の窓すべて。いちばん速く動くが甘め
      正直 : 30 秒以上前に保存した重みで、まばたき・噛みしめ・頭の動きの無い窓だけ (直近 5 分)
      偶然 : 「3 分前の正解」で学んだ同じ作りの学習器を、正直と同じ条件で (直近 5 分)
    「正直」が「偶然」を十分上回ったら、その操作は使える。
    """

    def __init__(self, actions: List[str], n_feat: int, lr: float = 0.02, l2: float = 1e-3,
                 mem_s: float = 1200.0, recency_s: float = 600.0, eval_lag_s: float = 30.0,
                 null_shift_s: float = 180.0, batch: int = 32, rate_hz: float = 40.0, seed: int = 0):
        self.actions = list(actions)
        A = len(actions)
        self.n_feat = n_feat
        self.lr, self.l2, self.batch, self.rate_hz = lr, l2, batch, rate_hz
        self.mem_s, self.recency_s = mem_s, recency_s
        self.eval_lag_s, self.null_shift_s = eval_lag_s, null_shift_s
        self.scaler = RunningScaler(n_feat)
        self.W = np.zeros((A, n_feat)); self.b = np.zeros(A)          # 本番
        self.Wn = np.zeros((A, n_feat)); self.bn = np.zeros(A)        # 偶然の比較用 (3 分前の正解で学ぶ)
        self.cap = int(mem_s / HOP_S) + 1
        self.MX = np.zeros((self.cap, n_feat)); self.MY = np.zeros((self.cap, A))
        self.MYN = np.full((self.cap, A), np.nan); self.MT = np.full(self.cap, -1e18)
        self.MM = np.ones((self.cap, n_feat), bool)      # 使ってよい特徴 (接触不良の電極は False)
        self.m_n = 0; self.m_head = 0
        self.hist: deque = deque()          # (t, y) 偶然の比較用に正解を覚えておく
        self.snaps: deque = deque()         # (t, W, b, Wn, bn)
        self._snap_t = -1e9
        self.now_acc = [Rolling(480) for _ in actions]
        self.real = [Rolling(1200) for _ in actions]
        self.null = [Rolling(1200) for _ in actions]
        self.acc_hist: deque = deque(maxlen=720)   # (t, 今, 正直, 偶然) 5 秒ごと = 1 時間
        self._acc_t = -1e9
        self.n_seen = 0
        self.n_trained = 0                  # 記憶に足した窓の数
        self.n_steps = 0                    # 重みを直した回数
        self.loss = float("nan")
        self.t_last = 0.0
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self._run = False
        self._th: Optional[threading.Thread] = None

    # ---- 裏のスレッド -------------------------------------------------
    def start(self) -> None:
        if self._th is None:
            self._run = True
            self._th = threading.Thread(target=self._loop, daemon=True, name="learner")
            self._th.start()

    def stop(self) -> None:
        self._run = False
        if self._th is not None:
            self._th.join(timeout=2.0)
            self._th = None

    def _loop(self) -> None:
        while self._run:
            t0 = time.perf_counter()
            try:
                did = self.train_step()
            except Exception as e:
                print("学習エラー:", e, flush=True); did = False
            dt = (1.0 / self.rate_hz) if did else 0.25
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))

    # ---- 推論・答え合わせ ---------------------------------------------
    def proba(self, x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        """いまの重みで、各操作を「押している」確率。mask が False の特徴は平均値 (= 0) として扱う。"""
        with self.lock:
            xs = self.scaler(x)
            if mask is not None:
                xs = xs * mask
            return _sig(self.W @ xs + self.b)

    def _null_label(self, t: float) -> Optional[np.ndarray]:
        while len(self.hist) > 1 and self.hist[1][0] <= t - self.null_shift_s:
            self.hist.popleft()
        if self.hist and self.hist[0][0] <= t - self.null_shift_s and self.hist[0][0] > t - self.null_shift_s - 5.0:
            return self.hist[0][1]
        return None

    def _lagged(self, t: float):
        best = None
        for s in self.snaps:
            if s[0] <= t - self.eval_lag_s:
                best = s
            else:
                break
        return best

    def observe(self, t: float, x: np.ndarray, y: np.ndarray, clean: bool = True, train: bool = True,
                mask: Optional[np.ndarray] = None) -> np.ndarray:
        """窓を 1 つ渡す。y は操作ごとの 0/1。今の重みで当ててから答え合わせし、記憶に足す (重みは裏で直る)。
        clean = まばたき・噛みしめ・頭の動きが無い窓 (正直・偶然の正解率はこの窓だけで数える)。
        train=False なら当てるだけ。mask = 使ってよい特徴 (緑 (接触良好) でない電極の特徴は False。学習にも推論にも使わない)。
        戻り値は今の確率。"""
        y = np.asarray(y, dtype=float)
        m = np.ones(self.n_feat, bool) if mask is None else np.asarray(mask, bool)
        if not m.any():
            train = False
        with self.lock:
            if train:
                self.scaler.update(x, m)
            xs = self.scaler(x) * m
            p = _sig(self.W @ xs + self.b)
            self.n_seen += 1
            self.t_last = t
            if train:
                for i in range(len(self.actions)):
                    self.now_acc[i].add(int(y[i]), int(p[i] > 0.5))
                self.hist.append((t, y.copy()))
                yn = self._null_label(t)
                snap = self._lagged(t)
                if snap is not None and clean:
                    pr = _sig(snap[1] @ xs + snap[2])
                    for i in range(len(self.actions)):
                        self.real[i].add(int(y[i]), int(pr[i] > 0.5))
                    if yn is not None:
                        pn = _sig(snap[3] @ xs + snap[4])
                        for i in range(len(self.actions)):
                            self.null[i].add(int(yn[i]), int(pn[i] > 0.5))
                h = self.m_head
                self.MX[h] = x; self.MY[h] = y; self.MT[h] = t
                self.MYN[h] = yn if yn is not None else np.nan
                self.MM[h] = m
                self.m_head = (h + 1) % self.cap; self.m_n = min(self.m_n + 1, self.cap)
                self.n_trained += 1
            if t - self._snap_t >= 10.0:
                self._snap_t = t
                self.snaps.append((t, self.W.copy(), self.b.copy(), self.Wn.copy(), self.bn.copy()))
                while len(self.snaps) > 2 and self.snaps[1][0] <= t - self.eval_lag_s - 30.0:
                    self.snaps.popleft()
            if t - self._acc_t >= 5.0:
                self._acc_t = t
                self.acc_hist.append((t,) + self.mean_acc())
        return p

    def train_step(self) -> bool:
        """記憶から、新しいものほど選ばれやすく、押した/押してないを半々にして、各操作の重みを 1 歩直す。"""
        with self.lock:
            n = self.m_n
            if n < 20:
                return False
            T = self.MT[:n]
            fresh = T >= self.t_last - self.mem_s
            X = self.scaler(self.MX[:n]) * self.MM[:n]
            w = np.exp(np.minimum(T - self.t_last, 0.0) / self.recency_s) * fresh
            losses = []
            for W, b, L in ((self.W, self.b, self.MY[:n]), (self.Wn, self.bn, self.MYN[:n])):
                for i in range(len(self.actions)):
                    yi = L[:, i]
                    pos = np.flatnonzero((yi == 1) & fresh); neg = np.flatnonzero((yi == 0) & fresh)
                    if len(pos) < 5 or len(neg) < 5:
                        continue
                    h = self.batch // 2
                    ip = self.rng.choice(pos, h, p=w[pos] / w[pos].sum())
                    ig = self.rng.choice(neg, h, p=w[neg] / w[neg].sum())
                    ii = np.concatenate([ip, ig])
                    xb, yb = X[ii], yi[ii]
                    pb = _sig(xb @ W[i] + b[i])
                    g = pb - yb
                    W[i] -= self.lr * (xb.T @ g / len(ii) + self.l2 * W[i])
                    b[i] -= self.lr * g.mean()
                    if W is self.W:
                        losses.append(float(-np.mean(yb * np.log(pb + 1e-9) + (1 - yb) * np.log(1 - pb + 1e-9))))
            if not losses:
                return False
            lv = float(np.mean(losses))
            self.loss = lv if not np.isfinite(self.loss) else 0.98 * self.loss + 0.02 * lv
            self.n_steps += 1
            return True

    # --------------------------------------------------------------
    def score(self, i: int) -> dict:
        now, npos_now, _ = self.now_acc[i].stats()
        r, npos, nneg = self.real[i].stats()
        n, _, _ = self.null[i].stats()
        return {"now": now, "acc": r, "null": n, "pos": npos, "neg": nneg, "pos_now": npos_now}

    def mean_acc(self) -> tuple:
        out = []
        for key in ("now", "acc", "null"):
            v = [self.score(i)[key] for i in range(len(self.actions))]
            v = [x for x in v if np.isfinite(x)]
            out.append(float(np.mean(v)) if v else float("nan"))
        return tuple(out)

    def ready(self, i: int, min_acc: float = 0.60, min_gain: float = 0.08, min_pos: int = 40) -> bool:
        s = self.score(i)
        return bool(np.isfinite(s["acc"]) and np.isfinite(s["null"]) and s["pos"] >= min_pos
                    and s["acc"] >= min_acc and s["acc"] - s["null"] >= min_gain)

    # --------------------------------------------------------------
    def _mem_ordered(self):
        n = self.m_n
        o = np.arange(n) if n < self.cap else np.r_[self.m_head:self.cap, 0:self.m_head]
        return self.MX[o].copy(), self.MY[o].copy(), self.MM[o].copy()

    def save(self, path: Path, meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            mx, my, mm = self._mem_ordered()
            arrs = dict(W=self.W.copy(), b=self.b.copy(), Wn=self.Wn.copy(), bn=self.bn.copy(),
                        mean=self.scaler.mean.copy(), var=self.scaler.var.copy(), k=np.array(self.scaler.k))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, mem_x=mx, mem_y=my, mem_m=mm, **arrs,
            meta=np.array(json.dumps(dict(meta, actions=self.actions, n_feat=self.n_feat), ensure_ascii=False)))
        tmp.replace(path)

    def load(self, path: Path, now: float, expect_feats: List[str]) -> dict:
        """前回の重み・記憶を引き継ぐ。記憶の時刻は「いまの少し前」に並べ直す (新しさで少し軽くなる)。
        正解率は引き継がない: 今日の窓で数え直す。"""
        with np.load(path, allow_pickle=False) as z:     # ファイルを開いたままにしない (Windows で名前を変えられなくなる)
            d = {k: z[k] for k in z.files}
        meta = json.loads(str(d["meta"]))
        if "mem_m" not in d:
            raise ValueError("接触不良の電極を除く前の学習器なので引き継がない")
        if meta.get("actions") != self.actions or meta.get("feature_names") != expect_feats:
            raise ValueError("前回と操作・特徴の組み合わせが違う (前回 %s / %s)" % (meta.get("actions"), meta.get("feature_names")))
        self.W, self.b, self.Wn, self.bn = d["W"].copy(), d["b"].copy(), d["Wn"].copy(), d["bn"].copy()
        self.scaler.mean, self.scaler.var = d["mean"].copy(), d["var"].copy()
        self.scaler.k = np.maximum(np.asarray(d["k"], float), self.scaler.n_warm) * np.ones(self.n_feat)
        mx, my, mm = d["mem_x"], d["mem_y"], d["mem_m"]
        keep = int(min(len(mx), self.cap // 2))      # 前回の分は記憶の半分まで
        mx, my, mm = mx[len(mx) - keep:], my[len(my) - keep:], mm[len(mm) - keep:]
        for j in range(keep):
            self.MX[j] = mx[j]; self.MY[j] = my[j]; self.MM[j] = mm[j]; self.MYN[j] = np.nan
            self.MT[j] = now - self.recency_s * 0.5 - (keep - j) * HOP_S
        self.m_n = keep; self.m_head = keep % self.cap
        self.t_last = now
        return meta


class KeyPlanner:
    """確率 → 押すキー。なめらかにしてから、ヒステリシス (on 以上で押す、off 未満で離す)。
    前後・左右は同じ組で強い方だけ。"""

    def __init__(self, actions: List[str], tau_s: float = 0.5, on: float = 0.70, off: float = 0.55):
        self.actions = actions
        self.k = min(1.0, HOP_S / tau_s)
        self.p = np.full(len(actions), 0.5)
        self.on, self.off = on, off
        self.held = set()

    def update(self, p: np.ndarray, allowed: List[bool]) -> set:
        self.p = self.p + self.k * (np.asarray(p) - self.p)
        want = set()
        for i, a in enumerate(self.actions):
            if not allowed[i]:
                continue
            thr = self.off if a in self.held else self.on
            if self.p[i] >= thr:
                want.add(a)
        for grp in {ACTION_BY_KEY[a].group for a in want}:
            same = [a for a in want if ACTION_BY_KEY[a].group == grp]
            if len(same) > 1:
                best = max(same, key=lambda a: self.p[self.actions.index(a)])
                want -= set(same) - {best}
        self.held = want
        return want

    def reset(self) -> None:
        self.held = set()
        self.p[:] = 0.5
