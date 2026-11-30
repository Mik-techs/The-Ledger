"""Lineup / news / context adjustments, stored in adjustments.json.
{ "Arsenal": {"attack": -0.10, "defence": 0.00, "reason": "Saka out; 1 win in last 4 without him"},
  "Chelsea": {"attack": 0.00, "defence": -0.08, "reason": "first-choice GK injured"} }
attack  : changes the team's own goals by exp(attack)  (-0.10 = about 10% fewer)
defence : positive = stronger defence (opponent scores exp(-defence) times as much)
Keep values within +/-0.25 and always write a reason."""
import json, math
from pathlib import Path

FILE = Path(__file__).parent / "adjustments.json"

def load():
    return json.loads(FILE.read_text()) if FILE.exists() else {}

def adjusted_goals(model, home, away, adj):
    lh, la = model.goals(home, away)
    h, a = adj.get(home, {}), adj.get(away, {})
    lh *= math.exp(h.get("attack", 0) - a.get("defence", 0))
    la *= math.exp(a.get("attack", 0) - h.get("defence", 0))
    return lh, la

BIAS_FILE = Path(__file__).parent / "team_bias.json"

def load_bias():
    return json.loads(BIAS_FILE.read_text()) if BIAS_FILE.exists() else {}

class BiasedModel:
    """Wraps the fitted model; multiplies goals by learned per-team scoring/conceding ratios."""
    def __init__(self, model, bias=None):
        self.model, self.bias = model, load_bias() if bias is None else bias
    def goals(self, home, away):
        lh, la = self.model.goals(home, away); b = self.bias
        lh *= b.get(home, {}).get("att", 1) * b.get(away, {}).get("conc", 1)
        la *= b.get(away, {}).get("att", 1) * b.get(home, {}).get("conc", 1)
        return lh, la
