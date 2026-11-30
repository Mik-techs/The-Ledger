"""Aggregate reviews: matchweek (last 7 days), month (per team), season (Aug-Jul).
Month and season reviews also update team_bias.json (shrunk scoring/conceding ratios),
which the next predictions use. Bias is measured against RAW model goals, so it never compounds."""
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import learn, adjust

REPORTS = Path(__file__).parent / "reports"
REVIEWS = Path(__file__).parent / "reviews.jsonl"
K = 8.0          # shrinkage: prior worth 8 expected goals of evidence
CLAMP = (0.8, 1.25)

def _window(kind, ref):
    if kind == "week": return ref - timedelta(days=6), ref
    if kind == "month": return ref.replace(day=1), ref
    y = ref.year if ref.month >= 8 else ref.year - 1
    return date(y, 8, 1), ref

def _tags(ids):
    out = defaultdict(int)
    if REVIEWS.exists():
        for line in REVIEWS.read_text().splitlines():
            r = json.loads(line)
            if r["id"] in ids:
                for t in r["tags"]: out[t] += 1
    return out

def _team_stats(rows):
    T = defaultdict(lambda: dict(n=0, pts=0, xpts=0.0, gf=0, ga=0, xgf=0.0, xga=0.0, rgf=0.0, rga=0.0))
    for r in rows:
        hg, ag = map(int, r["score"].split("-"))
        ph, pd, pa = float(r["pred_h"]), float(r["pred_d"]), float(r["pred_a"])
        for side, g, c, pts, xp, xg_, xc_, rg, rc in (
            ("home", hg, ag, 3 if hg > ag else 1 if hg == ag else 0, 3 * ph + pd, float(r["adj_lh"]), float(r["adj_la"]), float(r["raw_lh"]), float(r["raw_la"])),
            ("away", ag, hg, 3 if ag > hg else 1 if hg == ag else 0, 3 * pa + pd, float(r["adj_la"]), float(r["adj_lh"]), float(r["raw_la"]), float(r["raw_lh"]))):
            t = T[r[side]]; t["n"] += 1; t["pts"] += pts; t["xpts"] += xp
            t["gf"] += g; t["ga"] += c; t["xgf"] += xg_; t["xga"] += xc_; t["rgf"] += rg; t["rga"] += rc
    return T

def _update_bias(T):
    bias = {}
    for team, t in T.items():
        att = (t["gf"] + K) / (t["rgf"] + K); conc = (t["ga"] + K) / (t["rga"] + K)
        bias[team] = {"att": round(float(np.clip(att, *CLAMP)), 3), "conc": round(float(np.clip(conc, *CLAMP)), 3), "n": t["n"]}
    adjust.BIAS_FILE.write_text(json.dumps(bias, indent=1))
    return bias

def run(kind, ref=None):
    ref = date.fromisoformat(ref) if ref else date.today()
    lo, hi = _window(kind, ref)
    rows = [r for r in learn._read() if r["result"] and lo <= date.fromisoformat(r["date"]) <= hi]
    out = [f"# {kind.upper()} REVIEW  {lo} to {hi}"]
    if not rows:
        print("\n".join(out + ["No settled matches in this window."])); return
    ys = [learn._y(r) for r in rows]
    P = [np.array([float(r["pred_h"]), float(r["pred_d"]), float(r["pred_a"])]) for r in rows]
    acc = np.mean([p.argmax() == y for p, y in zip(P, ys)]); ll = np.mean([learn._ll(p, y) for p, y in zip(P, ys)])
    xg = sum(float(r["adj_lh"]) + float(r["adj_la"]) for r in rows)
    ag_ = sum(sum(map(int, r["score"].split("-"))) for r in rows)
    out += [f"Matches {len(rows)} | accuracy {acc:.0%} | log-loss {ll:.3f}",
            f"Goals: expected {xg:.1f}, actual {ag_}",
            f"Draws: predicted {np.mean([p[1] for p in P]):.0%}, actual {np.mean([y == 1 for y in ys]):.0%}"]
    M = [(p, r) for p, r in zip(P, rows) if r["mkt_h"] != ""]
    if M:
        mk = [np.array([float(r["mkt_h"]), float(r["mkt_d"]), float(r["mkt_a"])]) for _, r in M]
        out.append(f"Vs crowd ({len(M)} matches): ours {np.mean([learn._ll(p, learn._y(r)) for p, r in M]):.3f}, "
                   f"crowd {np.mean([learn._ll(m, learn._y(r)) for m, (_, r) in zip(mk, M)]):.3f}")
    tags = _tags({int(r["id"]) for r in rows})
    if tags:
        out.append("Recurring causes: " + ", ".join(f"{t} {c}/{len(rows)}" for t, c in sorted(tags.items(), key=lambda x: -x[1])[:6]))
    if kind in ("month", "season"):
        sea = [r for r in learn._read() if r["result"] and _window("season", ref)[0] <= date.fromisoformat(r["date"]) <= ref]
        T = _team_stats([{**r, "score": r["score"]} for r in (rows if kind == "month" else sea)])
        out.append("\nTeam view (points: actual vs expected | goals scored/conceded vs expected):")
        for team, t in sorted(T.items(), key=lambda x: -(abs(x[1]["pts"] - x[1]["xpts"]))):
            if t["n"] < 3: continue
            d = t["pts"] - t["xpts"]
            flag = "OVER-performing our view" if d / t["n"] > 0.7 else "UNDER-performing our view" if d / t["n"] < -0.7 else ""
            out.append(f"  {team}: {t['pts']} vs {t['xpts']:.1f} pts | GF {t['gf']} vs {t['xgf']:.1f} | GA {t['ga']} vs {t['xga']:.1f} {flag}")
        bias = _update_bias(_team_stats(sea))
        moved = {k: v for k, v in bias.items() if v["n"] >= 5 and (abs(v["att"] - 1) > .05 or abs(v["conc"] - 1) > .05)}
        out.append(f"Team ratings corrected for next predictions: {len(moved)} teams (saved to team_bias.json)")
        for k, v in sorted(moved.items()): out.append(f"  {k}: scoring x{v['att']}, conceding x{v['conc']}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{kind}_{hi}.md").write_text("\n".join(out))
    print("\n".join(out))
