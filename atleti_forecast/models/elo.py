"""Turn ClubElo ratings into win/draw/loss probabilities.

Elo gives an expected score (win = 1, draw = 0.5). We find the pair of Poisson goal
rates, with a typical total of goals, whose expected score matches the Elo one; that
gives a realistic draw probability and a most likely scoreline as well.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .dixon_coles import outcome_probs, score_matrix

AVG_GOALS_PER_TEAM = 1.35


def elo_expected_score(elo_home: float, elo_away: float, home_adv: float = 65.0, neutral: bool = False) -> float:
    dr = elo_home - elo_away + (0.0 if neutral else home_adv)
    return 1.0 / (1.0 + 10 ** (-dr / 400))


def elo_goal_rates(expected: float, mu: float = AVG_GOALS_PER_TEAM) -> tuple[float, float]:
    def gap(k):
        hw, d, _ = outcome_probs(score_matrix(mu * np.exp(k), mu * np.exp(-k)))
        return hw + 0.5 * d - expected
    k = brentq(gap, -4, 4)
    return float(mu * np.exp(k)), float(mu * np.exp(-k))


def elo_score_matrix(elo_home: float, elo_away: float, home_adv: float = 65.0, neutral: bool = False) -> np.ndarray:
    lh, la = elo_goal_rates(elo_expected_score(elo_home, elo_away, home_adv, neutral))
    return score_matrix(lh, la)
