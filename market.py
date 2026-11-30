"""Market view = what the crowd believes. Convert bookmaker odds to probabilities."""
import numpy as np

def implied(h, d, a):
    """Decimal odds -> probabilities with the bookmaker margin removed."""
    raw = np.array([1/h, 1/d, 1/a])
    return raw / raw.sum()

def compare(model_p, market_p, home, away, threshold=0.07):
    """model_p/market_p = (home, draw, away). Flags where model and crowd disagree."""
    names = [f"{home} win", "Draw", f"{away} win"]
    rows = []
    for n, m, k in zip(names, model_p, market_p):
        gap = m - k
        flag = "crowd OVER-rates" if gap < -threshold else "crowd UNDER-rates" if gap > threshold else "agree"
        rows.append((n, m, k, gap, flag))
    return rows
