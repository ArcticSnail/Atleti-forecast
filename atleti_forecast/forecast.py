"""Blend Dixon-Coles and Elo into one forecast per upcoming fixture."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import EloLookup
from .models.dixon_coles import DixonColes, outcome_probs
from .models.elo import elo_score_matrix

FULL_CONFIDENCE_MATCHES = 15  # opponent matches in training data before Dixon-Coles gets full weight


@dataclass
class Forecast:
    match_id: int
    utc_date: str
    competition: str
    stage: str | None
    opponent: str
    venue: str                 # "home", "away" or "neutral" (from Atlético's point of view)
    p_win: float
    p_draw: float
    p_loss: float
    xg_for: float
    xg_against: float
    likely_score: str          # Atlético goals first
    models: dict               # weight of each model in the blend
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def upcoming_fixtures(team_matches: pd.DataFrame, n: int, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="UTC")
    up = team_matches[team_matches["status"].isin(["SCHEDULED", "TIMED"]) & (team_matches["utc_date"] > now)]
    return up.sort_values("utc_date").head(n)


def forecast_fixture(fx: pd.Series, team_id: int, dc: DixonColes | None, elo: EloLookup | None,
                     dc_weight: float = 0.6, elo_home_adv: float = 65.0) -> Forecast:
    atl_home = int(fx["home_id"]) == team_id
    neutral = str(fx.get("stage") or "").upper() == "FINAL"
    opp_name = fx["away_name"] if atl_home else fx["home_name"]
    opp_id = int(fx["away_id"] if atl_home else fx["home_id"])

    mats, weights, notes = {}, {}, []

    if dc is not None and dc.knows(team_id):
        mats["dixon_coles"] = dc.score_matrix(fx["home_id"], fx["away_id"], neutral)
        n_opp = dc.n_matches(opp_id)
        weights["dixon_coles"] = dc_weight * min(1.0, n_opp / FULL_CONFIDENCE_MATCHES)
        if n_opp == 0:
            notes.append("opponent not in training data")

    if elo is not None:
        e_home = elo.elo(fx["home_name"], fx["home_short"])
        e_away = elo.elo(fx["away_name"], fx["away_short"])
        if e_home is not None and e_away is not None:
            mats["elo"] = elo_score_matrix(e_home, e_away, elo_home_adv, neutral)
            weights["elo"] = 1.0 - weights.get("dixon_coles", 0.0)
        else:
            notes.append("no Elo match for a team name")

    if not mats:
        raise RuntimeError(f"No model could rate fixture {fx['match_id']}")
    if sum(weights.values()) == 0:          # e.g. Dixon-Coles alone with an unknown opponent
        weights = {k: 1.0 for k in mats}
        notes.append("low confidence")
    total = sum(weights.values())
    weights = {k: round(v / total, 3) for k, v in weights.items() if v > 0}

    m = sum(weights[k] * mats[k] for k in weights)
    hw, d, aw = outcome_probs(m)
    goals = np.arange(m.shape[0])
    xg_home, xg_away = float(m.sum(1) @ goals), float(m.sum(0) @ goals)
    i, j = np.unravel_index(np.argmax(m), m.shape)

    if not atl_home:
        hw, aw, xg_home, xg_away, i, j = aw, hw, xg_away, xg_home, j, i
    return Forecast(
        match_id=int(fx["match_id"]),
        utc_date=pd.Timestamp(fx["utc_date"]).isoformat(),
        competition=str(fx["competition"]),
        stage=fx.get("stage"),
        opponent=str(opp_name),
        venue="neutral" if neutral else ("home" if atl_home else "away"),
        p_win=round(hw, 4), p_draw=round(d, 4), p_loss=round(aw, 4),
        xg_for=round(xg_home, 2), xg_against=round(xg_away, 2),
        likely_score=f"{i}-{j}",
        models=weights,
        note="; ".join(notes),
    )
