"""Usage:
  python data.py                       # download data (needs internet)
  python cli.py predict E0 Arsenal Chelsea
  python cli.py table E0               # team strength ranking
  python cli.py backtest E0
  python cli.py result 12 2 2        # record final score for logged prediction #12
  python cli.py review 12 facts.json # post-match: what went out of place vs our pre-match view
  python cli.py period week|month|season   # aggregate review of a period (saved in reports/)
  python cli.py cycle                # after each matchweek: week + month + season + learn
  python cli.py lessons              # recurring causes across reviewed matches
  python cli.py learn                # retune from settled matches (needs 20)
  python cli.py report               # accuracy, calibration, vs crowd
  python cli.py compare E0 Arsenal Chelsea 1.8 3.6 4.5   # last 3 = bookmaker odds H D A
"""
import sys
import numpy as np
import data, adjust, market, learn, review, period
from model import PoissonModel, backtest

def main():
    cmd = sys.argv[1]
    if cmd == "result":            # python cli.py result 12 2 2
        print("saved" if learn.record_result(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])) else "id not found"); return
    if cmd == "review":            # python cli.py review 12 facts.json
        import json; review.review(int(sys.argv[2]), json.load(open(sys.argv[3]))); return
    if cmd == "lessons": review.lessons(); return
    if cmd == "period":            # python cli.py period week|month|season [YYYY-MM-DD]
        period.run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None); return
    if cmd == "cycle":             # run after each matchweek: week + month + season + learn
        for k in ("week", "month", "season"): period.run(k)
        learn.learn(); return
    if cmd == "learn": learn.learn(); return
    if cmd == "report": learn.report(); return
    league = sys.argv[2]
    df = data.load(); df = df[df.League == league]
    if cmd == "backtest":
        print(backtest(df)); return
    m = PoissonModel().fit(df)
    if cmd == "table":
        rows = sorted(m.teams, key=lambda t: -(m.att[t] + m.dfn[t]))
        for i, t in enumerate(rows, 1):
            print(f"{i:2d}. {t:20s} att {m.att[t]:+.2f}  def {m.dfn[t]:+.2f}")
    elif cmd == "predict":
        h, a = sys.argv[3], sys.argv[4]
        adj = adjust.load()
        bm = adjust.BiasedModel(m)
        p = m.predict(h, a, goals=adjust.adjusted_goals(bm, h, a, adj))
        for t in (h, a):
            if t in adj: print(f"Adjusted {t}: {adj[t].get('reason', '')}")
        mk = None
        if len(sys.argv) >= 8:     # optional odds: H D A -> logs and uses learned calibration
            mk = market.implied(*[float(x) for x in sys.argv[5:8]])
        raw = np.array([p["home_win"], p["draw"], p["away_win"]])
        fin = learn.calibrate(raw, mk)
        pid = learn.log_prediction(league, h, a, bm.goals(h, a), adjust.adjusted_goals(bm, h, a, adj),
                                   fin, mk, {t: adj[t] for t in (h, a) if t in adj}, raw=m.goals(h, a))
        print(f"[logged as #{pid}] Learned-calibrated: Home {fin[0]:.0%} Draw {fin[1]:.0%} Away {fin[2]:.0%}")
        print(f"{h} vs {a}\n xG {p['home_xg']:.2f}-{p['away_xg']:.2f}")
        print(f" Home {p['home_win']:.0%}  Draw {p['draw']:.0%}  Away {p['away_win']:.0%}")
        print(f" Over 2.5 {p['over_2.5']:.0%}  BTTS {p['btts']:.0%}")
        print(" Likely:", ", ".join(f"{s} ({q:.0%})" for s, q in p["top_scores"]))

    if cmd == "compare":   # python cli.py compare E0 Arsenal Chelsea 1.8 3.6 4.5
        h, a = sys.argv[3], sys.argv[4]
        odds = [float(x) for x in sys.argv[5:8]]
        p = m.predict(h, a, goals=adjust.adjusted_goals(m, h, a, adjust.load()))
        mp = (p["home_win"], p["draw"], p["away_win"])
        for n, mo, k, g, f in market.compare(mp, market.implied(*odds), h, a):
            print(f"{n:22s} model {mo:.0%}  crowd {k:.0%}  gap {g:+.0%}  {f}")

if __name__ == "__main__":
    main()
