"""The prediction engine.

For every past candle we ask a concrete question: "If I had bought here with a stop at sl_atr × ATR and a target at
rr × that distance, would the TARGET have been hit before the STOP within `horizon` candles?" (and the same for a sell).
That answer is the label. A gradient-boosted tree model learns, from all indicators + all expert votes, the
PROBABILITY that the answer is yes.

It is always tested walk-forward: trained only on the past, then asked about candles it has never seen. Its honest
out-of-sample hit rate is reported, and the bot uses that probability to decide whether a trade is worth taking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from .experts import EXPERTS, ensemble
from .indicators import ALL_FEATURES, WARMUP

MODEL_COLUMNS = ALL_FEATURES + [f"vote_{e}" for e in EXPERTS] + ["vote", "regime_code"]
MIN_COVERAGE = 0.6     # a column missing in more than 40% of the training rows is not used at all (train AND live)
REGIME_CODE = {"ranging": 0, "mixed": 1, "trending": 2, "wild": 3}


@dataclass
class Barrier:
    sl_atr: float = 1.5     # stop distance in ATRs
    rr: float = 2.0         # target = rr × stop distance
    horizon: int = 24       # give up (exit at market) after this many candles


def add_votes(f: pd.DataFrame) -> pd.DataFrame:
    vote, reg, v = ensemble(f)
    out = f.copy()
    for e in EXPERTS:
        out[f"vote_{e}"] = v[e]
    out["vote"], out["regime"] = vote, reg
    out["regime_code"] = reg.map(REGIME_CODE).astype(float)
    return out


def labels(f: pd.DataFrame, b: Barrier) -> pd.DataFrame:
    """1 if the target is reached before the stop (both in the same candle counts as a LOSS), else 0.
    The last `horizon` candles have no answer yet (NaN)."""
    c, h, l, atr = f["close"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy(), f["atr"].to_numpy()
    n = len(f)
    long_y, short_y = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - b.horizon):
        risk = b.sl_atr * atr[i]
        if not np.isfinite(risk) or risk <= 0:
            continue
        lt, ls = c[i] + b.rr * risk, c[i] - risk
        st, ss = c[i] - b.rr * risk, c[i] + risk
        long_res = short_res = 0.0
        long_done = short_done = False
        for j in range(i + 1, i + 1 + b.horizon):
            if not long_done:
                if l[j] <= ls:
                    long_done = True
                elif h[j] >= lt:
                    long_res, long_done = 1.0, True
            if not short_done:
                if h[j] >= ss:
                    short_done = True
                elif l[j] <= st:
                    short_res, short_done = 1.0, True
            if long_done and short_done:
                break
        long_y[i], short_y[i] = long_res, short_res
    return pd.DataFrame({"y_long": long_y, "y_short": short_y}, index=f.index)


def _new_model() -> HistGradientBoostingClassifier:
    # small, heavily regularised trees: markets are noisy and a big model just memorises the past
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=250, min_samples_leaf=60,
                                          l2_regularization=2.0, random_state=7)


@dataclass
class Predictor:
    barrier: Barrier = field(default_factory=Barrier)
    long_model: HistGradientBoostingClassifier | None = None
    short_model: HistGradientBoostingClassifier | None = None
    trained_rows: int = 0
    columns: list = field(default_factory=list)          # the columns this model actually uses

    def fit(self, f: pd.DataFrame, y: pd.DataFrame, rows: np.ndarray | None = None) -> "Predictor":
        """Train on the rows of `f` (one coin, or several coins stacked) whose outcome is known."""
        ok = y["y_long"].notna().to_numpy() & (rows if rows is not None else (np.arange(len(f)) >= WARMUP))
        X = f.loc[ok, MODEL_COLUMNS]
        self.columns = [c for c in MODEL_COLUMNS if X[c].notna().mean() >= MIN_COVERAGE]
        X = X[self.columns]
        self.long_model = _new_model().fit(X, y.loc[ok, "y_long"].astype(int))
        self.short_model = _new_model().fit(X, y.loc[ok, "y_short"].astype(int))
        self.trained_rows = int(ok.sum())
        return self

    def predict(self, f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = f[self.columns]
        return self.long_model.predict_proba(X)[:, 1], self.short_model.predict_proba(X)[:, 1]


def stack(frames: dict, ys: dict) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Several coins -> one training table (rows after each coin's warm-up only)."""
    fs, yy, ok = [], [], []
    for k, f in frames.items():
        fs.append(f[["ts"] + MODEL_COLUMNS])
        yy.append(ys[k][["y_long", "y_short"]])
        ok.append(np.arange(len(f)) >= WARMUP)
    return pd.concat(fs, ignore_index=True), pd.concat(yy, ignore_index=True), np.concatenate(ok)


def candle_ms(f: pd.DataFrame) -> int:
    return int(np.median(np.diff(f["ts"].to_numpy()[-500:])))


def walk_forward_pooled(frames: dict, ys: dict, b: Barrier, targets: list | None = None, train_min: int = 1500,
                        step: int = 250, max_train: int = 8000, start_ts: int | None = None) -> dict:
    """Out-of-sample probabilities for the `targets` coins, from a model trained on ALL coins in `frames`.

    Time moves forward in blocks of `step` candles. For each block, the model is trained only on rows (of any
    coin) whose outcome was already known before the block started, from the last `max_train` candles of time."""
    targets = targets or list(frames)
    tf_ms = candle_ms(frames[targets[0]])
    X, Y, ok = stack(frames, ys)
    ts = X["ts"].to_numpy()
    resolved = ts + (b.horizon + 1) * tf_ms               # when each row's outcome became known
    out = {k: pd.DataFrame({"p_long": np.nan, "p_short": np.nan}, index=frames[k].index) for k in targets}
    starts = [frames[k]["ts"].iat[WARMUP + train_min] for k in targets if len(frames[k]) > WARMUP + train_min]
    if not starts:
        return out
    t0, t_end = min(starts), max(frames[k]["ts"].iat[-1] for k in targets)
    if start_ts is not None:
        t0 = max(t0, int(start_ts))
    while t0 <= t_end:
        t1 = t0 + step * tf_ms
        rows = ok & (resolved <= t0) & (ts >= t0 - max_train * tf_ms)
        if rows.sum() >= train_min // 2:
            pred = Predictor(b).fit(X, Y, rows)
            for k in targets:
                f = frames[k]
                sel = ((f["ts"] >= t0) & (f["ts"] < t1)).to_numpy()
                if sel.any():
                    pl, ps = pred.predict(f.loc[sel])
                    out[k].loc[sel, "p_long"], out[k].loc[sel, "p_short"] = pl, ps
        t0 = t1
    return out


def walk_forward(f: pd.DataFrame, y: pd.DataFrame, b: Barrier, train_min: int = 1500, step: int = 250,
                 max_train: int = 8000) -> pd.DataFrame:
    """Single-coin walk-forward: the model is only ever asked about candles it has never seen."""
    return walk_forward_pooled({"_": f}, {"_": y}, b, None, train_min, step, max_train)["_"]


def quality(p: pd.Series, y: pd.Series, threshold: float) -> dict:
    """How good were the out-of-sample predictions?"""
    ok = p.notna() & y.notna()
    if ok.sum() < 50 or y[ok].nunique() < 2:
        return {"samples": int(ok.sum())}
    sel = ok & (p >= threshold)
    return {
        "samples": int(ok.sum()),
        "auc": round(float(roc_auc_score(y[ok], p[ok])), 3),           # 0.5 = coin flip, higher = real skill
        "base_rate": round(float(y[ok].mean()), 3),                      # how often the target is hit anyway
        "picked": int(sel.sum()),
        "picked_hit_rate": round(float(y[sel].mean()), 3) if sel.sum() else None,
    }


def auc_or_nan(p: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() < 200 or len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], p[ok]))


def rolling_skill(p: pd.Series, y: pd.Series, horizon: int, window: int = 2000, every: int = 250) -> np.ndarray:
    """For each candle: how good were the model's predictions over the last `window` candles whose outcome was
    ALREADY KNOWN at that time (outcomes take `horizon` candles to resolve). Uses no future information."""
    n = len(p)
    out = np.full(n, np.nan)
    pa, ya = p.to_numpy(dtype=float), y.to_numpy(dtype=float)
    last = np.nan
    for i in range(n):
        if i % every == 0:
            end = i - horizon
            last = auc_or_nan(pa[max(0, end - window):end], ya[max(0, end - window):end]) if end > 0 else np.nan
        out[i] = last
    return out
