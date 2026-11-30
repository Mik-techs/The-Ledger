"""Download and load match data for the Big 5 leagues from football-data.co.uk."""
import sys
from pathlib import Path
import pandas as pd

LEAGUES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga",
           "I1": "Serie A", "F1": "Ligue 1"}
SEASONS = ["2223", "2324", "2425", "2526"]  # 22/23 .. 25/26
CACHE = Path(__file__).parent / "data"
URL = "https://www.football-data.co.uk/mmz4281/{s}/{l}.csv"

def download(seasons=SEASONS):
    CACHE.mkdir(exist_ok=True)
    for s in seasons:
        for l in LEAGUES:
            out = CACHE / f"{l}_{s}.csv"
            try:
                pd.read_csv(URL.format(s=s, l=l), encoding="latin-1").to_csv(out, index=False)
                print("ok", out.name)
            except Exception as e:
                print("fail", out.name, e)

def load():
    frames = []
    for f in sorted(CACHE.glob("*.csv")):
        league = f.name.split("_")[0]
        df = pd.read_csv(f)
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
        df["League"] = league
        for c in ("B365H", "B365D", "B365A"):
            if c not in df: df[c] = float("nan")
        frames.append(df[["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "B365H", "B365D", "B365A"]])
    if not frames:
        sys.exit("No data. Run: python data.py")
    return pd.concat(frames).sort_values("Date").reset_index(drop=True)

if __name__ == "__main__":
    download()
