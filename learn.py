"""Learning loop: log predictions -> record results -> learn calibration -> apply.
Learns 3 things from settled matches (shrunk toward neutral, needs MIN_N matches):
  adj_scale     : how much to trust the manual lineup/news adjustments (1 = as written)
  draw_boost    : fixes systematic under/over-prediction of draws
  market_weight : how much to blend in the bookmaker/crowd probabilities
"""
import csv, json, math
from datetime import date
from pathlib import Path
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize_scalar

LOG = Path(__file__).parent / "predictions.csv"
PARAMS = Path(__file__).parent / "params.json"
FIELDS = ["id", "date", "league", "home", "away", "base_lh", "base_la", "adj_lh", "adj_la",
          "mkt_h", "mkt_d", "mkt_a", "raw_lh", "raw_la", "adjustments", "pred_h", "pred_d", "pred_a", "result", "score"]
DEFAULT = {"adj_scale": 1.0, "draw_boost": 1.0, "market_weight": 0.0, "n": 0}
MIN_N = 20

def grid_probs(lh, la, n=10):
    g = np.arange(n + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()])

def load_params():
    return json.loads(PARAMS.read_text()) if PARAMS.exists() else dict(DEFAULT)

def calibrate(p, market=None, params=None):
    """Apply learned corrections to raw (home, draw, away) probabilities."""
    P = params or load_params()
    p = np.array(p, float); p[1] *= P["draw_boost"]; p /= p.sum()
    if market is not None and P["market_weight"] > 0:
        p = (1 - P["market_weight"]) * p + P["market_weight"] * np.array(market)
    return p

def _read():
    if not LOG.exists(): return []
    with open(LOG, newline="") as f: return list(csv.DictReader(f))

def _write(rows):
    with open(LOG, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)

def log_prediction(league, home, away, base, adj_goals, final_p, market=None, adjustments=None, raw=None, when=None):
    rows = _read(); pid = len(rows) + 1
    m = market if market is not None else ["", "", ""]
    raw = raw or base
    rows.append({"id": pid, "date": (when or date.today()).isoformat(), "raw_lh": raw[0], "raw_la": raw[1], "league": league, "home": home, "away": away,
                 "base_lh": base[0], "base_la": base[1], "adj_lh": adj_goals[0], "adj_la": adj_goals[1],
                 "mkt_h": m[0], "mkt_d": m[1], "mkt_a": m[2],
                 "adjustments": json.dumps(adjustments or {}),
                 "pred_h": final_p[0], "pred_d": final_p[1], "pred_a": final_p[2], "result": "", "score": ""})
    _write(rows); return pid

def record_result(pid, hg, ag):
    rows = _read()
    for r in rows:
        if int(r["id"]) == pid:
            r["score"] = f"{hg}-{ag}"; r["result"] = "H" if hg > ag else "D" if hg == ag else "A"
            _write(rows); return True
    return False

def _settled():
    return [r for r in _read() if r["result"]]

def _y(r): return {"H": 0, "D": 1, "A": 2}[r["result"]]
def _ll(p, y): return -math.log(max(p[y], 1e-9))

def learn(verbose=True):
    S = _settled(); P = dict(DEFAULT); P["n"] = len(S)
    if len(S) < MIN_N:
        if verbose: print(f"Only {len(S)} settled matches; need {MIN_N}. Keeping defaults.")
        PARAMS.write_text(json.dumps(P)); return P
    ys = [_y(r) for r in S]
    base = [(float(r["base_lh"]), float(r["base_la"])) for r in S]
    adj = [(float(r["adj_lh"]), float(r["adj_la"])) for r in S]
    # 1) adjustment scale: lambda = base * (adj/base)^s, penalty pulls s toward 1
    def f_s(s):
        tot = 0
        for (bh, ba), (ah, aa), y in zip(base, adj, ys):
            tot += _ll(grid_probs(bh * (ah / bh) ** s, ba * (aa / ba) ** s), y)
        return tot / len(S) + 0.5 * (s - 1) ** 2 / len(S)
    P["adj_scale"] = float(minimize_scalar(f_s, bounds=(0, 2), method="bounded").x)
    # probabilities using the learned scale, then 2) draw boost
    pr = [grid_probs(bh * (ah / bh) ** P["adj_scale"], ba * (aa / ba) ** P["adj_scale"])
          for (bh, ba), (ah, aa) in zip(base, adj)]
    def f_d(d):
        tot = 0
        for p, y in zip(pr, ys):
            q = p.copy(); q[1] *= d; q /= q.sum(); tot += _ll(q, y)
        return tot / len(S) + 0.5 * (d - 1) ** 2 / len(S)
    P["draw_boost"] = float(minimize_scalar(f_d, bounds=(0.7, 1.6), method="bounded").x)
    # 3) market blend, only on matches that have odds
    M = [(p, r) for p, r in zip(pr, S) if r["mkt_h"] != ""]
    if len(M) >= MIN_N:
        def f_w(w):
            tot = 0
            for p, r in M:
                q = p.copy(); q[1] *= P["draw_boost"]; q /= q.sum()
                mk = np.array([float(r["mkt_h"]), float(r["mkt_d"]), float(r["mkt_a"])])
                tot += _ll((1 - w) * q + w * mk, _y(r))
            return tot / len(M)
        P["market_weight"] = float(minimize_scalar(f_w, bounds=(0, 1), method="bounded").x)
    PARAMS.write_text(json.dumps(P, indent=1))
    if verbose: print("Learned:", {k: round(v, 3) if isinstance(v, float) else v for k, v in P.items()})
    return P

def report():
    S = _settled()
    if not S: print("No settled matches yet."); return
    ys = [_y(r) for r in S]
    fin = [np.array([float(r["pred_h"]), float(r["pred_d"]), float(r["pred_a"])]) for r in S]
    print(f"Settled: {len(S)}   Logged: {len(_read())}")
    print(f"Accuracy {np.mean([p.argmax() == y for p, y in zip(fin, ys)]):.0%}   "
          f"log-loss {np.mean([_ll(p, y) for p, y in zip(fin, ys)]):.3f}")
    M = [(p, r) for p, r in zip(fin, S) if r["mkt_h"] != ""]
    if M:
        mk = [np.array([float(r["mkt_h"]), float(r["mkt_d"]), float(r["mkt_a"])]) for _, r in M]
        print(f"On {len(M)} matches with odds: ours {np.mean([_ll(p, _y(r)) for p, r in M]):.3f} "
              f"vs crowd {np.mean([_ll(m, _y(r)) for m, (_, r) in zip(mk, M)]):.3f} (lower is better)")
    print("Calibration (predicted vs actual):")
    for k, name in enumerate(["Home", "Draw", "Away"]):
        pk = np.array([p[k] for p in fin]); ak = np.array([y == k for y in ys])
        print(f"  {name}: predicted {pk.mean():.0%}  actual {ak.mean():.0%}")
