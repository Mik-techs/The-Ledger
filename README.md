# Football Analytics AI (Big 5 leagues)

Leagues: E0 = Premier League, SP1 = La Liga, D1 = Bundesliga, I1 = Serie A, F1 = Ligue 1.
Use team names exactly as in the CSVs (e.g. "Man City", "Ath Madrid").

## Setup (once)
    pip install pandas numpy scipy
    python data.py                      # downloads 4 seasons for all 5 leagues

## Commands
    python cli.py backtest E0                          # walk-forward accuracy test
    python cli.py table E0                             # team strength ranking
    python cli.py predict E0 Arsenal "Man City" 1.9 3.6 4.2   # predict + log (odds H D A optional)
    python cli.py compare E0 Arsenal "Man City" 1.9 3.6 4.2   # model vs crowd
    python cli.py result 12 2 2                        # record final score for prediction #12
    python cli.py review 12 facts.json                 # post-match: what went out of place
    python cli.py lessons                              # recurring causes across reviews
    python cli.py period week|month|season             # aggregate review, saved in reports/
    python cli.py learn                                # retune settings (needs 20 settled matches)
    python cli.py cycle                                # week + month + season + learn

## Matchweek routine
Before the matchweek (1-2 days out)
1. python data.py                       (refresh results)
2. Collect team news (injuries, lineups, form, rivalry); write entries with reasons in adjustments.json
3. python cli.py predict <league> <home> <away> <oddsH> <oddsD> <oddsA>   (one per match; note each ID)

After each match
1. Gather facts into facts.json (score required; xG, goals, red_cards, absent optional)
2. python cli.py review <id> facts.json

After the last match of the week
1. python cli.py cycle
2. Read the newest file in reports/

## Rules
- Log every match, including the ones you dislike. Skipped matches ruin the learning.
- Do not edit adjustments.json after kickoff.
- Do not trust learned settings before ~20 settled matches, or team corrections before ~10 matches per team.
- Adjustments are judgment. Treat them as hypotheses until the data supports them.

## facts.json format
    {"score": "2-2", "xg": [1.9, 1.3],
     "goals": [{"team": "home", "minute": 12}, {"team": "away", "minute": 40}],
     "red_cards": [{"team": "away", "minute": 60}],
     "absent": ["Raya"],
     "notes": "free text"}

## Files
data.py (download/load), model.py (Poisson goals model), market.py (odds -> crowd probabilities),
adjust.py (news adjustments + team bias), learn.py (logging + calibration), review.py (per-match review),
period.py (week/month/season reviews), cli.py (commands).
Created while running: predictions.csv, params.json, team_bias.json, lessons.json, reviews.jsonl, reports/.
