"""
Pull 3-point stats from EuroLeague game box scores.
Aggregates team stats per game (sum of player stats).
"""

import requests
import time
import pandas as pd
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"

# Load game list
games_df = pd.read_csv(OUT_DIR / "euroleague_games.csv")

all_stats = []
total = 0

for year in sorted(games_df["year"].unique()):
    season_code = f"E{year}"
    season_games = games_df[games_df["year"] == year]
    game_codes = sorted(season_games["round"].dropna().unique())

    # Get all game codes for this season
    url = f"https://api-live.euroleague.net/v2/competitions/E/seasons/{season_code}/games"
    try:
        resp = requests.get(url, timeout=30,
                            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        if resp.status_code != 200:
            print(f"  {season_code}: HTTP {resp.status_code}", flush=True)
            continue
        api_games = resp.json().get("data", [])
        codes = sorted(set(g["gameCode"] for g in api_games if g.get("played")))
    except Exception as e:
        print(f"  {season_code}: {e}", flush=True)
        continue

    print(f"{season_code}: {len(codes)} games...", flush=True)

    for gc in codes:
        url = f"https://api-live.euroleague.net/v2/competitions/E/seasons/{season_code}/games/{gc}/stats"
        try:
            resp = requests.get(url, timeout=20,
                                headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
            if resp.status_code != 200:
                continue

            data = resp.json()
            for side, label in [("local", "home"), ("road", "away")]:
                players = data.get(side, {}).get("players", [])
                fg3a = sum(p.get("stats", {}).get("fieldGoalsAttempted3", 0) or 0 for p in players)
                fg3m = sum(p.get("stats", {}).get("fieldGoalsMade3", 0) or 0 for p in players)
                fga = sum(p.get("stats", {}).get("fieldGoalsAttemptedTotal", 0) or 0 for p in players)
                fgm = sum(p.get("stats", {}).get("fieldGoalsMadeTotal", 0) or 0 for p in players)
                fta = sum(p.get("stats", {}).get("freeThrowsAttempted", 0) or 0 for p in players)
                ftm = sum(p.get("stats", {}).get("freeThrowsMade", 0) or 0 for p in players)
                pts = sum(p.get("stats", {}).get("points", 0) or 0 for p in players)

                all_stats.append({
                    "season": f"{year}-{str(year+1)[-2:]}",
                    "year": year,
                    "game_code": gc,
                    "location": label,
                    "fg3a": fg3a, "fg3m": fg3m,
                    "fga": fga, "fgm": fgm,
                    "fta": fta, "ftm": ftm,
                    "pts": pts,
                })
                total += 1
        except:
            pass

        time.sleep(0.3)

    print(f"  Collected {total} team-game rows so far", flush=True)

df = pd.DataFrame(all_stats)
if len(df) > 0:
    df.to_csv(OUT_DIR / "euroleague_box_scores.csv", index=False)
    print(f"\nSaved {len(df)} rows to data/euroleague_box_scores.csv")
else:
    print("No data.")
