"""Time-weighted Dixon-Coles model (Dixon & Coles, 1997).

Each team gets an attack and a defence rating; expected goals are
    log(lambda_home) = home_adv + attack[home] + defence[away]
    log(lambda_away) =            attack[away] + defence[home]
Older matches count less (exponential decay), and a ridge penalty pulls teams with
few matches towards the average. The rho term corrects the Poisson model for the
low-scoring results 0-0, 1-0, 0-1 and 1-1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

MAX_GOALS = 10


def tau(x, y, lh, la, rho):
    """Dixon-Coles adjustment factor for low scores (vectorised)."""
    out = np.ones(np.broadcast(x, y, lh, la).shape)
    x, y, lh, la = np.broadcast_arrays(x, y, lh, la)
    m00, m01, m10, m11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)
    out[m00] = 1 - lh[m00] * la[m00] * rho
    out[m01] = 1 + lh[m01] * rho
    out[m10] = 1 + la[m10] * rho
    out[m11] = 1 - rho
    return out


@dataclass
class DixonColes:
    half_life_days: float = 240.0
    ridge: float = 1.0

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "DixonColes":
        df = matches.dropna(subset=["home_goals", "away_goals"])
        if df.empty:
            raise ValueError("No finished matches to train on")
        as_of = as_of or df["utc_date"].max()
        teams = pd.unique(pd.concat([df["home_id"], df["away_id"]]))
        self.team_index = {int(t): i for i, t in enumerate(teams)}
        n = len(teams)
        hi = df["home_id"].map(lambda t: self.team_index[int(t)]).to_numpy()
        ai = df["away_id"].map(lambda t: self.team_index[int(t)]).to_numpy()
        hg = df["home_goals"].to_numpy(float)
        ag = df["away_goals"].to_numpy(float)
        days = (as_of - df["utc_date"]).dt.total_seconds().to_numpy() / 86400
        w = np.exp(-np.log(2) / self.half_life_days * np.clip(days, 0, None))

        def nll(p):
            att, dfn, home = p[:n], p[n:2 * n], p[-1]
            log_lh = home + att[hi] + dfn[ai]
            log_la = att[ai] + dfn[hi]
            lh, la = np.exp(log_lh), np.exp(log_la)
            ll = w * (hg * log_lh - lh + ag * log_la - la)
            # gradient of the weighted Poisson log-likelihood
            rh, ra = w * (hg - lh), w * (ag - la)
            g_att = np.bincount(hi, rh, n) + np.bincount(ai, ra, n)
            g_def = np.bincount(ai, rh, n) + np.bincount(hi, ra, n)
            g = -np.concatenate([g_att, g_def, [rh.sum()]])
            pen = self.ridge * (att @ att + dfn @ dfn)
            g[:2 * n] += 2 * self.ridge * np.concatenate([att, dfn])
            return -ll.sum() + pen, g

        x0 = np.zeros(2 * n + 1)
        x0[-1] = 0.25
        res = minimize(nll, x0, jac=True, method="L-BFGS-B")
        self.attack, self.defence, self.home_adv = res.x[:n], res.x[n:2 * n], float(res.x[-1])

        lh = np.exp(self.home_adv + self.attack[hi] + self.defence[ai])
        la = np.exp(self.attack[ai] + self.defence[hi])
        rho_res = minimize_scalar(
            lambda r: -np.sum(w * np.log(np.clip(tau(hg, ag, lh, la, r), 1e-10, None))),
            bounds=(-0.2, 0.2), method="bounded",
        )
        self.rho = float(rho_res.x)
        # effective (time-weighted) number of matches per team, used to judge confidence
        self.weight_per_team = np.bincount(hi, w, n) + np.bincount(ai, w, n)
        self.matches_per_team = np.bincount(hi, minlength=n) + np.bincount(ai, minlength=n)
        return self

    def knows(self, team_id: int) -> bool:
        return int(team_id) in self.team_index

    def n_matches(self, team_id: int) -> int:
        i = self.team_index.get(int(team_id))
        return 0 if i is None else int(self.matches_per_team[i])

    def expected_goals(self, home_id: int, away_id: int, neutral: bool = False) -> tuple[float, float]:
        def ratings(t):
            i = self.team_index.get(int(t))
            return (0.0, 0.0) if i is None else (self.attack[i], self.defence[i])  # unknown = average
        ah, dh = ratings(home_id)
        aa, da = ratings(away_id)
        home = 0.0 if neutral else self.home_adv
        return float(np.exp(home + ah + da)), float(np.exp(aa + dh))

    def score_matrix(self, home_id: int, away_id: int, neutral: bool = False) -> np.ndarray:
        lh, la = self.expected_goals(home_id, away_id, neutral)
        return score_matrix(lh, la, self.rho)


def score_matrix(lh: float, la: float, rho: float = 0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    m *= tau(g[:, None], g[None, :], np.full_like(m, lh), np.full_like(m, la), rho)
    return m / m.sum()


def outcome_probs(m: np.ndarray) -> tuple[float, float, float]:
    """(home win, draw, away win) from a score matrix."""
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum())
