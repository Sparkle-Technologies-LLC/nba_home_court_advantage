# The NBA's Disappearing Home Court Advantage

A data-driven investigation into the 43-year decline of home court advantage in the NBA (1983–2026), analyzing 52,000+ NBA games and 4,600+ EuroLeague games to systematically test what's causing it.

## Key Finding

Home teams won **67.9%** of games in 1983–84. By 2023–24, that number had fallen to **54.3%**. After testing 10 hypotheses, the evidence points to the **3-point revolution** as the primary structural driver — not travel, crowds, scheduling, or pace of play.

## Hypotheses Tested

| # | Hypothesis | Result |
|---|-----------|--------|
| 1 | 3-Point Revolution | **Primary cause** (r = -0.88) |
| 2 | FTA / Referee Channel | **Key mechanism** (r = 0.85) |
| 3 | Short 3PT Line Experiment (1994–97) | **Causal evidence** |
| 4 | EuroLeague Control Group | **Strongest evidence** |
| 5 | Load Management / B2Bs | Secondary factor (~15–20%) |
| 6 | COVID / Crowds | Revealed, not caused |
| 7 | Travel Distance | Ruled out (r = -0.01) |
| 8 | Time Zones / Jet Lag | Ruled out (no trend) |
| 9 | Pace of Play | Ruled out (opposite direction) |
| 10 | Seasonal Fatigue | Ruled out (flat across months) |
| 11 | Weekend Crowds | Ruled out (-0.1 pp) |

## Data

All data is in the `data/` directory:

- **`all_games.csv`** — 104,698 team-game records from 43 NBA seasons (1983–84 through 2025–26)
- **`games_YYYY_YY.csv`** — Per-season files with regular season and playoff data
- **`euroleague_games.csv`** — 4,638 EuroLeague game results (2007–2025)
- **`euroleague_box_scores.csv`** — 9,276 EuroLeague team box scores with shooting stats

### NBA Game Data Fields

`SEASON_ID`, `TEAM_ID`, `TEAM_ABBREVIATION`, `TEAM_NAME`, `GAME_ID`, `GAME_DATE`, `MATCHUP`, `WL`, `MIN`, `PTS`, `FGM`, `FGA`, `FG_PCT`, `FG3M`, `FG3A`, `FG3_PCT`, `FTM`, `FTA`, `FT_PCT`, `OREB`, `DREB`, `REB`, `AST`, `STL`, `BLK`, `TOV`, `PF`, `PLUS_MINUS`, `SEASON`, `SEASON_TYPE`

Home games are identified by `" vs. "` in the `MATCHUP` field; away games contain `" @ "`.

## Code

All analysis scripts are in the `code/` directory:

### Data Collection
| Script | Description |
|--------|-------------|
| `pull_games.py` | Initial NBA game data pull via nba_api |
| `pull_all.py` | Comprehensive NBA pull with retry logic |
| `pull_euroleague.py` | EuroLeague game results from public API |
| `pull_euroleague_3pt.py` | EuroLeague box scores with 3PT stats |
| `pull_team_ages.py` | Team roster ages from NBA API |
| `pull_quarter_stats.py` | Quarter-level team stats from NBA API |

### Analysis & Visualization
| Script | Description |
|--------|-------------|
| `home_court_analysis.py` | Core HCA decline analysis (Figure 1) |
| `home_court_by_team.py` | Per-franchise HCA breakdown (Figure 2) |
| `plot_last_season_home.py` | 2024–25 home win rates (Figure 3) |
| `plot_hca_diff_2024_25.py` | 2024–25 home-away splits (Figure 4) |
| `load_management_analysis.py` | B2B and load management effects (Figure 5) |
| `three_point_hca_analysis.py` | 3-point revolution analysis (Figure 6) |
| `scoring_edge_breakdown.py` | Scoring edge decomposition (Figure 6a) |
| `causal_analysis.py` | Short 3PT line + travel distance tests (Figure 8) |
| `tz_referee_analysis.py` | Time zones and FTA proxy analysis (Figure 9) |
| `intl_and_quarter_analysis.py` | NBA vs EuroLeague comparison (Figure 10) |
| `pace_analysis.py` | Pace of play analysis (Figure 11) |
| `season_and_weekend_analysis.py` | Monthly and day-of-week analysis (Figure 12) |

## Data Sources

- **NBA**: stats.nba.com via [nba_api](https://github.com/swar/nba_api) (1983–2026)
- **EuroLeague**: api-live.euroleague.net public API (2007–2025)
- **European domestic leagues**: Academic research (Pollard & Gomez)

## Requirements

```
pip install nba_api pandas matplotlib numpy scipy beautifulsoup4 euroleague-api requests
```

## Author

[Sparkle Technologies](https://sparkletechnologies.com)

## License

This project is for research and educational purposes.
