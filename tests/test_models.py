import numpy as np
import pandas as pd
import pytest

from atleti_forecast.config import Settings
from atleti_forecast.data import EloLookup, matches_to_frame, normalize
from atleti_forecast.demo import DemoSource
from atleti_forecast.models.dixon_coles import DixonColes, outcome_probs, score_matrix
from atleti_forecast.models.elo import elo_expected_score, elo_score_matrix
from atleti_forecast.pipeline import run
from atleti_forecast.tracking import load_history, settle


def simulate(n_teams=12, rounds=8, home=0.25, seed=1):
    rng = np.random.default_rng(seed)
    att, dfn = rng.normal(0, 0.3, n_teams), rng.normal(0, 0.3, n_teams)
    att -= att.mean(); dfn -= dfn.mean()
    rows, now = [], pd.Timestamp("2026-06-01", tz="UTC")
    for r in range(rounds):
        for i in range(n_teams):
            for j in range(n_teams):
                if i != j:
                    rows.append(dict(match_id=len(rows), utc_date=now - pd.Timedelta(days=r),
                                     home_id=i, away_id=j,
                                     home_goals=rng.poisson(np.exp(home + att[i] + dfn[j])),
                                     away_goals=rng.poisson(np.exp(att[j] + dfn[i]))))
    return pd.DataFrame(rows), att, dfn, now


def test_dixon_coles_recovers_parameters():
    df, att, dfn, now = simulate()
    m = DixonColes(half_life_days=1e6, ridge=0.01).fit(df, as_of=now)
    assert m.home_adv == pytest.approx(0.25, abs=0.06)
    assert abs(m.rho) < 0.08                       # data is plain Poisson
    assert np.corrcoef(m.attack, att)[0, 1] > 0.9
    assert np.corrcoef(m.defence, dfn)[0, 1] > 0.9


def test_probabilities_sum_to_one():
    for rho in (-0.1, 0, 0.1):
        assert sum(outcome_probs(score_matrix(1.6, 0.9, rho))) == pytest.approx(1, abs=1e-9)


def test_elo_matrix_matches_elo_expectation():
    m = elo_score_matrix(1900, 1750, home_adv=65)
    w, d, _ = outcome_probs(m)
    assert w + d / 2 == pytest.approx(elo_expected_score(1900, 1750, 65), abs=1e-6)
    assert 0.15 < d < 0.35


def test_name_matching():
    lk = EloLookup(pd.DataFrame({"Club": ["Atletico", "Real Madrid", "Bayern", "Man City", "Sociedad"],
                                 "Elo": [1, 2, 3, 4, 5]}))
    assert lk.club_for("Club Atlético de Madrid", "Atleti") == "Atletico"
    assert lk.club_for("Real Madrid CF", "Real Madrid") == "Real Madrid"
    assert lk.club_for("FC Bayern München", "Bayern") == "Bayern"
    assert lk.club_for("Manchester City FC", "Man City") == "Man City"
    assert lk.club_for("Real Sociedad de Fútbol", "Real Sociedad") == "Sociedad"
    assert normalize("Club Atlético de Madrid") == "atletico madrid"


def test_regular_time_score_is_used():
    raw = [{"id": 1, "utcDate": "2026-01-01T20:00:00Z", "status": "FINISHED", "stage": "LAST_16",
            "competition": {"code": "CDR"}, "homeTeam": {"id": 78, "name": "A", "shortName": "A"},
            "awayTeam": {"id": 2, "name": "B", "shortName": "B"},
            "score": {"fullTime": {"home": 2, "away": 1}, "regularTime": {"home": 1, "away": 1}}}]
    df = matches_to_frame(raw)
    assert (df.home_goals[0], df.away_goals[0]) == (1, 1)


def test_full_pipeline_and_update_logic(tmp_path):
    s = Settings()
    s.state_file, s.history_csv = tmp_path / "state.json", tmp_path / "history.csv"
    s.latest_json, s.latest_md, s.readme = tmp_path / "l.json", tmp_path / "l.md", tmp_path / "README.md"
    s.readme.write_text("x\n<!-- FORECAST:START -->\nold\n<!-- FORECAST:END -->\ny\n")
    now = pd.Timestamp("2026-12-04 12:00", tz="UTC")
    src = DemoSource(now)
    quiet = lambda *a: None

    assert run(s, source=src, now=now, log=quiet) is True        # first run: forecast
    assert run(s, source=src, now=now, log=quiet) is False       # no new match: skip
    assert "Win" in s.readme.read_text() and "old" not in s.readme.read_text()
    hist = load_history(s.history_csv)
    assert len(hist) == 3 and list(hist.horizon) == [1, 2, 3]
    for _, r in hist.iterrows():
        assert r.p_win + r.p_draw + r.p_loss == pytest.approx(1, abs=1e-3)

    # Next fixture gets played: Atlético win 2-0 -> new run, and the old forecast is scored
    i = src.all.index[src.all.match_id == 900000][0]
    src.all.loc[i, ["status", "home_goals", "away_goals"]] = ["FINISHED", 0, 2]
    later = now + pd.Timedelta(days=4)
    assert run(s, source=src, now=later, log=quiet) is True
    hist = load_history(s.history_csv)
    scored = hist.dropna(subset=["brier"])
    assert list(scored.result) == ["W"]
    assert len(hist) == 5   # 3 + 2 (only two fixtures left in the demo)
