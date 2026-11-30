# The Ledger

A football match-prediction and post-match review toolkit for the Big 5 European leagues:

- English Premier League — `E0`
- Spanish La Liga — `SP1`
- German Bundesliga — `D1`
- Italian Serie A — `I1`
- French Ligue 1 — `F1`

The Ledger combines team-strength estimates, Poisson goal distributions, crowd odds, and optional news or lineup adjustments. It also logs settled predictions and uses the results to review mistakes and tune settings over time.

The repository includes both a command-line workflow and a mobile-friendly browser interface in `index.html`.

## Important

This project is an analytics and decision-review tool, not a guarantee of betting profits. Historical backtests can overestimate future performance, and learned settings should be treated cautiously until enough settled matches have accumulated.

## Prerequisites

- Python 3
- An internet connection when refreshing match data

## Setup

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy
python data.py
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

`data.py` downloads several seasons of match data for all five supported leagues. Use team names exactly as they appear in the downloaded CSV files, for example `Man City` and `Ath Madrid`.

## Browser interface

Open `index.html` directly in a browser, or serve the repository locally:

```bash
python -m http.server 8000
```

Then visit `http://localhost:8000`.

The browser interface lets you:

- Enter expected goals or team averages
- Add decimal odds for the home, draw, and away outcomes
- Apply news and lineup adjustments
- Save predictions and enter final results
- Review recurring causes and report periods
- Export or import ledger state

## Command-line usage

```bash
python cli.py backtest E0
python cli.py table E0
python cli.py predict E0 Arsenal "Man City" 1.9 3.6 4.2
python cli.py compare E0 Arsenal "Man City" 1.9 3.6 4.2
python cli.py result 12 2 2
python cli.py review 12 facts.json
python cli.py lessons
python cli.py period week
python cli.py period month
python cli.py period season
python cli.py learn
python cli.py cycle
```

- `backtest` runs a walk-forward accuracy test.
- `table` ranks team strength for a league.
- `predict` generates and logs a prediction. Odds for home, draw, and away are optional.
- `compare` compares the model probabilities with the market odds.
- `result` records a final score for a previously logged prediction.
- `review` compares a settled match with the saved prediction.
- `lessons` lists recurring review causes.
- `period` creates weekly, monthly, or season reports.
- `learn` recalibrates settings after at least 20 settled matches.
- `cycle` runs period reports and learning together.

## Matchweek routine

Before matchweek:

1. Run `python data.py` to refresh results.
2. Collect injuries, lineup, form, and rivalry information.
3. Record adjustments in `adjustments.json`, including a reason for every judgment.
4. Create one prediction per match and keep each prediction ID.

After each match:

1. Gather the score and any available facts into `facts.json`.
2. Run `python cli.py review <prediction-id> facts.json`.

After the final match of the week:

1. Run `python cli.py cycle`.
2. Open the newest report in `reports/`.

## `facts.json` format

```json
{
  "score": "2-2",
  "xg": [1.9, 1.3],
  "goals": [
    { "team": "home", "minute": 12 },
    { "team": "away", "minute": 40 }
  ],
  "red_cards": [
    { "team": "away", "minute": 60 }
  ],
  "absent": ["Raya"],
  "notes": "free text"
}
```

Only `score` is required. xG, goals, red cards, absences, and notes improve the post-match review but can be omitted.

## Working rules

- Log every match, including matches you dislike or expect to lose. Skipped matches introduce selection bias.
- Do not edit `adjustments.json` after kickoff.
- Do not rely on learned settings until about 20 settled matches are available.
- Team corrections should be treated cautiously until a team has about 10 settled matches.
- News adjustments are hypotheses, not facts, until the results support them.

## Project files

- `data.py` — downloads and loads match data
- `model.py` — Poisson goals model
- `market.py` — converts bookmaker odds into probabilities
- `adjust.py` — news adjustments and team bias
- `learn.py` — calibration and persistent settings
- `review.py` — post-match analysis
- `period.py` — weekly, monthly, and season reports
- `cli.py` — command-line interface
- `index.html` — browser interface

Running the project creates files such as `predictions.csv`, `params.json`, `team_bias.json`, `lessons.json`, `reviews.jsonl`, and `reports/`.

## License

Licensed under the MIT License. See [LICENSE](LICENSE).
