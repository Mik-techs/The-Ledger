"""Post-match review: compare the stored pre-match analysis with what actually happened,
label what was out of place, and keep a running tally of recurring causes.
facts.json (only 'score' is required, add whatever you know):
{"score": "2-2", "xg": [1.9, 1.3],
 "goals": [{"team": "home", "minute": 12}, {"team": "away", "minute": 40}, ...],
 "red_cards": [{"team": "away", "minute": 60}],
 "absent": ["Raya"],            # key players who actually missed it (not in our adjustments)
 "notes": "free text"}"""
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import poisson
import learn

LESSONS = Path(__file__).parent / "lessons.json"

def _row(pid):
    for r in learn._read():
        if int(r["id"]) == pid: return r
    raise SystemExit(f"No prediction #{pid}")

def _lead_blown(goals):
    """Return teams that led and then failed to win."""
    h = a = 0; led = set()
    for g in sorted(goals, key=lambda x: x["minute"]):
        h += g["team"] == "home"; a += g["team"] == "away"
        if h > a: led.add("home")
        if a > h: led.add("away")
    blown = []
    if "home" in led and h <= a: blown.append("home")
    if "away" in led and a <= h: blown.append("away")
    return blown

def review(pid, facts):
    r = _row(pid); hg, ag = map(int, facts["score"].split("-"))
    if not r["result"]: learn.record_result(pid, hg, ag); r = _row(pid)
    home, away = r["home"], r["away"]
    p = np.array([float(r["pred_h"]), float(r["pred_d"]), float(r["pred_a"])])
    y = {"H": 0, "D": 1, "A": 2}[r["result"]]
    bl = (float(r["base_lh"]), float(r["base_la"])); al = (float(r["adj_lh"]), float(r["adj_la"]))
    tags, lines = [], []

    # 1. Was the outcome a surprise?
    lines.append(f"Result {facts['score']}; we gave that outcome {p[y]:.0%}. "
                 + ("Surprise." if p[y] < 0.25 else "Reasonable outcome."))
    if p.argmax() != y: tags.append("wrong_winner_call")

    # 2. Goals vs expected (Poisson tail: how unusual was each team's goal count?)
    for side, g, lam in ((home, hg, al[0]), (away, ag, al[1])):
        tail = poisson.sf(g - 1, lam) if g > lam else poisson.cdf(g, lam)
        lines.append(f"{side}: expected {lam:.2f} goals, scored {g} (chance of this or more extreme {tail:.0%})")
        if tail < 0.12: tags.append(f"goal_count_unusual_{'over' if g > lam else 'under'}")

    # 3. Model wrong or just luck? needs xG
    if "xg" in facts:
        for side, xg, lam, g in ((home, facts["xg"][0], al[0], hg), (away, facts["xg"][1], al[1], ag)):
            if abs(xg - lam) > 0.6:
                tags.append("model_misjudged_chances"); lines.append(f"{side}: created xG {xg:.1f} vs our {lam:.1f} -> we misjudged the game itself")
            if abs(g - xg) > 1.0:
                tags.append("finishing_luck"); lines.append(f"{side}: scored {g} from {xg:.1f} xG -> finishing variance, not model error")

    # 4. Did our manual adjustments help? (closer to reality than the base model?)
    adj = json.loads(r["adjustments"] or "{}")
    if adj:
        eb = abs(bl[0] - hg) + abs(bl[1] - ag); ea = abs(al[0] - hg) + abs(al[1] - ag)
        verdict = "helped" if ea < eb - 0.05 else "hurt" if ea > eb + 0.05 else "made no difference"
        lines.append(f"Adjustments ({', '.join(adj)}) {verdict}: goal error {eb:.2f} -> {ea:.2f}")
        tags.append(f"adjustments_{verdict.replace(' ', '_')}")

    # 5. Events that were not in the pre-match picture
    for rc in facts.get("red_cards", []):
        tags.append("red_card"); lines.append(f"Red card ({rc['team']}, {rc['minute']}'): changes the game; model has no in-game awareness")
    goals = facts.get("goals", [])
    for side in _lead_blown(goals):
        tags.append("blown_lead"); lines.append(f"{home if side == 'home' else away} led and failed to win")
    if goals and min(g["minute"] for g in goals) <= 10: tags.append("early_goal")
    if any(g["minute"] >= 85 for g in goals): tags.append("late_goal")
    for who in facts.get("absent", []):
        tags.append("unmodelled_absence"); lines.append(f"Absence not in our adjustments: {who}")
    if facts.get("notes"): lines.append("Notes: " + facts["notes"])

    # 6. Save and tally
    L = json.loads(LESSONS.read_text()) if LESSONS.exists() else {"reviews": 0, "tags": {}}
    L["reviews"] += 1
    for t in set(tags): L["tags"][t] = L["tags"].get(t, 0) + 1
    LESSONS.write_text(json.dumps(L, indent=1))
    with open(Path(__file__).parent / "reviews.jsonl", "a") as f:
        f.write(json.dumps({"id": pid, "date": r["date"], "home": home, "away": away, "score": facts["score"],
                            "tags": sorted(set(tags))}) + "\n")
    print(f"\nREVIEW #{pid}: {home} vs {away}"); [print(" -", l) for l in lines]
    print(" Tags:", ", ".join(sorted(set(tags))) or "none")
    return tags

def lessons():
    if not LESSONS.exists(): print("No reviews yet."); return
    L = json.loads(LESSONS.read_text()); n = L["reviews"]
    print(f"Recurring causes across {n} reviewed matches:")
    for t, c in sorted(L["tags"].items(), key=lambda x: -x[1]):
        note = "  <- recurring: consider a model change" if n >= 5 and c / n >= 0.3 else ""
        print(f"  {t}: {c}/{n}{note}")
