"""Time-weighted Poisson model (Dixon-Coles style, no low-score correction).
Each team has attack + defence strength; plus a home advantage term.
Fit per league by maximum likelihood with exponential time decay."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

class PoissonModel:
    def __init__(self, half_life_days=365):
        self.xi = np.log(2) / half_life_days

    def fit(self, df, as_of=None):
        as_of = as_of or df["Date"].max()
        df = df[df["Date"] <= as_of]
        self.teams = sorted(set(df.HomeTeam) | set(df.AwayTeam))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df.HomeTeam.map(idx).values; a = df.AwayTeam.map(idx).values
        gh = df.FTHG.values; ga = df.FTAG.values
        w = np.exp(-self.xi * (as_of - df["Date"]).dt.days.values)

        def nll(p):
            att, dfn, ha, mu = p[:n], p[n:2*n], p[2*n], p[2*n+1]
            lh = np.exp(mu + ha + att[h] - dfn[a]); la = np.exp(mu + att[a] - dfn[h])
            ll = w * (gh*np.log(lh) - lh + ga*np.log(la) - la)
            reg = 0.01 * (np.sum(att**2) + np.sum(dfn**2))  # ridge keeps it stable
            return -ll.sum() + reg

        p0 = np.zeros(2*n + 2); p0[2*n+1] = 0.2
        r = minimize(nll, p0, method="L-BFGS-B")
        self.att = dict(zip(self.teams, r.x[:n])); self.dfn = dict(zip(self.teams, r.x[n:2*n]))
        self.ha, self.mu = r.x[2*n], r.x[2*n+1]
        return self

    def goals(self, home, away):
        lh = np.exp(self.mu + self.ha + self.att[home] - self.dfn[away])
        la = np.exp(self.mu + self.att[away] - self.dfn[home])
        return lh, la

    def predict(self, home, away, max_goals=10, goals=None):
        lh, la = goals if goals else self.goals(home, away)
        g = np.arange(max_goals + 1)
        m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        return {"home_xg": lh, "away_xg": la,
                "home_win": np.tril(m, -1).sum(), "draw": np.trace(m),
                "away_win": np.triu(m, 1).sum(),
                "over_2.5": m[np.add.outer(g, g) > 2].sum(),
                "btts": m[1:, 1:].sum(),
                "top_scores": sorted(((f"{i}-{j}", m[i, j]) for i in range(6) for j in range(6)),
                                     key=lambda x: -x[1])[:3]}

def backtest(df, start_frac=0.7, step_days=30):
    """Walk-forward: refit monthly, predict next month. Returns log-loss & accuracy vs baseline."""
    cut = df["Date"].quantile(start_frac); end = df["Date"].max()
    ll, ok, base, n = 0, 0, 0, 0
    # baseline = league-wide home/draw/away frequencies
    train0 = df[df.Date <= cut]
    bf = np.array([(train0.FTHG > train0.FTAG).mean(), (train0.FTHG == train0.FTAG).mean(),
                   (train0.FTHG < train0.FTAG).mean()])
    t = cut
    while t < end:
        nxt = t + pd.Timedelta(days=step_days)
        m = PoissonModel().fit(df, as_of=t)
        test = df[(df.Date > t) & (df.Date <= nxt) & df.HomeTeam.isin(m.teams) & df.AwayTeam.isin(m.teams)]
        for r in test.itertuples():
            p = m.predict(r.HomeTeam, r.AwayTeam)
            pr = np.array([p["home_win"], p["draw"], p["away_win"]])
            y = 0 if r.FTHG > r.FTAG else 1 if r.FTHG == r.FTAG else 2
            ll += -np.log(max(pr[y], 1e-9)); base += -np.log(bf[y]); ok += pr.argmax() == y; n += 1
        t = nxt
    return {"matches": n, "log_loss": ll/n, "baseline_log_loss": base/n, "accuracy": ok/n}
