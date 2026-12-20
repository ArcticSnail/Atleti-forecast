# 🔴⚪ Atleti Forecast

A fan-made forecasting system for **Atlético de Madrid**. After every match Atleti finishes, it predicts the
**win / draw / loss** probabilities for the next three games in any competition and posts them below.

<!-- FORECAST:START -->
### Next 3 matches: Atlético Madrid

_Updated after **at Celta 2-0 (PD)** · generated 2026-12-20 20:06 UTC_

| Date (UTC) | Competition | Opponent | Venue | Win | Draw | Loss | Likely score |
|---|---|---|---|---:|---:|---:|:---:|
| Sat 02 Jan 13:00 | La Liga | Rayo Vallecano de Madrid | away | **52%** | 25% | 23% | 1-1 |
| Sat 09 Jan 13:00 | La Liga | Real Racing Club de Santander | home | **82%** | 11% | 7% | 3-0 |
| Sun 17 Jan 00:00 | La Liga | Real Sociedad de Fútbol | home | **70%** | 17% | 13% | 2-1 |

```
Rayo Vallecano de Madr W ██████████            52%
                       D █████                 25%
                       L █████                 23%
Real Racing Club de Sa W ████████████████      82%
                       D ██                    11%
                       L █                      7%
Real Sociedad de Fútbo W ██████████████        70%
                       D ███                   17%
                       L ███                   13%
```

Track record: 12 scored forecasts, mean Brier score **0.897** (lower is better; a coin-flip 1/3 each scores 0.667).
<!-- FORECAST:END -->

---

## How it works

```
football-data.org ──► results & fixtures ──► Dixon-Coles model ──┐
                                                                 ├─► blended W/D/L ──► README + predictions/
ClubElo ───────────► Elo ratings (all of Europe) ──► Elo model ──┘
```

1. **Has Atleti played?** Every 2 hours a GitHub Action asks football-data.org for Atleti's latest finished match.
   If it's the same one as last time, the action stops. That check costs one API call.
2. **Refit the goal model.** A time-weighted [Dixon-Coles](https://doi.org/10.1111/1467-9876.00065) model is
   fitted on La Liga and Champions League results from the last few seasons, plus Atleti's own cup games. Each team
   gets an attack and a defence rating, and recent matches count more (half-life 240 days).
3. **Add Elo.** [ClubElo](http://clubelo.com) ratings cover every European club, which helps against Champions
   League or Copa del Rey opponents the goal model has rarely seen. The Elo edge is turned into goal
   expectations, which give a realistic draw rate.
4. **Blend.** For an opponent with plenty of data, the result is 60% Dixon-Coles and 40% Elo. The less the goal
   model knows about the opponent, the more Elo counts.
5. **Keep score.** Every forecast is saved to `predictions/history.csv`. Once the match is played, the forecast is
   graded with a Brier score and log loss, so you can see how good the model really is.

Probabilities are for the **90-minute result**: extra time and penalties are ignored.

## Set it up on your GitHub

1. Get a free API key at <https://www.football-data.org/client/register>.
2. Create a new repository and push this folder to it:
   ```bash
   git init && git add . && git commit -m "Atleti forecast"
   git branch -M main
   git remote add origin https://github.com/<you>/atleti-forecast.git
   git push -u origin main
   ```
3. In the repo, go to **Settings → Secrets and variables → Actions → New repository secret**.
   Name it `FOOTBALL_DATA_API_KEY` and paste the key.
4. Go to **Actions → Update forecast → Run workflow**, tick *force*, and run it. The README will
   update with the first forecast. After that, it updates itself after every Atleti match.

> GitHub pauses scheduled workflows in repos with no activity for 60 days. The bot's own commits after each match
> keep it active during the season. Over a long summer break you may need to re-enable it under the Actions tab.

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m atleti_forecast --demo                 # synthetic data, no key needed
export FOOTBALL_DATA_API_KEY=your_key
python -m atleti_forecast --dry-run --force      # print a live forecast, write nothing
python -m atleti_forecast                        # update only if a new match has finished
pytest -q                                        # tests
```

## Project layout

| Path | What it does |
|---|---|
| `atleti_forecast/data.py` | football-data.org client (rate-limited for the free tier), ClubElo download, team-name matching |
| `atleti_forecast/models/dixon_coles.py` | Time-weighted Dixon-Coles model with ridge shrinkage |
| `atleti_forecast/models/elo.py` | Elo rating gap → goal expectations → W/D/L |
| `atleti_forecast/forecast.py` | Blends both models for each upcoming fixture |
| `atleti_forecast/tracking.py` | Detects new results, scores old forecasts |
| `atleti_forecast/report.py` | Writes `predictions/latest.json`, `latest.md` and the block at the top of this README |
| `data/elo_aliases.json` | Manual name fixes when a club's name differs between the two data sources |
| `.github/workflows/update-forecast.yml` | The scheduled job |

## Tuning

Every setting in `atleti_forecast/config.py` can be overridden with an environment variable, e.g.
`HALF_LIFE_DAYS=180`, `DC_WEIGHT=0.5`, `TRAINING_SEASONS_BACK=3`, `N_FIXTURES=5`, `USE_ELO=0`.
If the log says *"no Elo match for a team name"*, add the football-data.org name and the ClubElo name to
`data/elo_aliases.json`.

## Ideas for later

- Pull in xG data for sharper team ratings
- Account for rotation before big Champions League nights
- Simulate the rest of the season for the title and top-4 odds
- A chart of the Brier score over time

## Data & disclaimer

Match data from [football-data.org](https://www.football-data.org), ratings from [ClubElo](http://clubelo.com).
This is an unofficial fan project with no affiliation to Club Atlético de Madrid. It's for fun, not betting. ¡Aúpa Atleti!
