"""Remembers the last finished match and scores past forecasts once results are in."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HISTORY_COLUMNS = [
    "generated_at", "after_match_id", "horizon", "match_id", "utc_date", "competition", "opponent",
    "venue", "p_win", "p_draw", "p_loss", "result", "brier", "log_loss",
]


def latest_finished(team_matches: pd.DataFrame) -> pd.Series | None:
    done = team_matches[team_matches["status"] == "FINISHED"]
    return None if done.empty else done.sort_values("utc_date").iloc[-1]


def load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n")


def result_for(row: pd.Series, team_id: int) -> str:
    """'W', 'D' or 'L' (90 minutes) from Atlético's point of view."""
    hg, ag = row["home_goals"], row["away_goals"]
    if hg == ag:
        return "D"
    atl_home = int(row["home_id"]) == team_id
    return "W" if (hg > ag) == atl_home else "L"


def load_history(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=HISTORY_COLUMNS)


def settle(history: pd.DataFrame, team_matches: pd.DataFrame, team_id: int) -> pd.DataFrame:
    """Fill in results, Brier score and log loss for forecasts whose match has been played."""
    done = team_matches[team_matches["status"] == "FINISHED"].dropna(subset=["home_goals", "away_goals"])
    results = {int(r.match_id): result_for(r, team_id) for _, r in done.iterrows()}
    history = history.copy()
    history["result"] = history["result"].astype(object)
    for idx, row in history.iterrows():
        if isinstance(row["result"], str) and row["result"]:
            continue
        res = results.get(int(row["match_id"]))
        if res is None:
            continue
        p = np.array([row["p_win"], row["p_draw"], row["p_loss"]], float)
        o = np.array([res == "W", res == "D", res == "L"], float)
        history.loc[idx, "result"] = res
        history.loc[idx, "brier"] = round(float(((p - o) ** 2).sum()), 4)
        history.loc[idx, "log_loss"] = round(float(-np.log(max(p[o == 1][0], 1e-12))), 4)
    return history


def append_forecasts(history: pd.DataFrame, forecasts, generated_at: str, after_match_id) -> pd.DataFrame:
    rows = [{
        "generated_at": generated_at, "after_match_id": after_match_id, "horizon": h,
        "match_id": f.match_id, "utc_date": f.utc_date, "competition": f.competition,
        "opponent": f.opponent, "venue": f.venue,
        "p_win": f.p_win, "p_draw": f.p_draw, "p_loss": f.p_loss,
        "result": None, "brier": None, "log_loss": None,
    } for h, f in enumerate(forecasts, start=1)]
    new = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
    return new if history.empty else pd.concat([history, new], ignore_index=True)


def accuracy_summary(history: pd.DataFrame) -> dict:
    scored = history.dropna(subset=["brier"])
    if scored.empty:
        return {"n": 0}
    return {
        "n": int(len(scored)),
        "brier": round(float(scored["brier"].mean()), 3),
        "log_loss": round(float(scored["log_loss"].mean()), 3),
        "baseline_brier": 0.667,  # always predicting 1/3-1/3-1/3
    }
