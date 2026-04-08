"""
Pull EuroLeague game results from the public API (2007-08 onward).
Extracts home/away teams, scores, and 3-point data.

Saves: data/euroleague_games.csv
"""

import requests
import time
import pandas as pd
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
OUT_DIR.mkdir(exist_ok=True)

BASE_URL = "https://api-live.euroleague.net/v2/competitions/E/seasons"

all_games = []

# EuroLeague API uses season codes like E2007, E2008, ...
for year in range(2007, 2025):
    season_code = f"E{year}"
    print(f"Fetching {season_code} ({year}-{year+1})...", flush=True)

    url = f"{BASE_URL}/{season_code}/games"
    try:
        resp = requests.get(url, timeout=30,
                            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code}", flush=True)
            time.sleep(2)
            continue

        data = resp.json()
        games = data.get("data", [])
        print(f"  {len(games)} games", flush=True)

        for g in games:
            if not g.get("played", False):
                continue

            local = g.get("local", {})
            road = g.get("road", {})
            local_club = local.get("club", {})
            road_club = road.get("club", {})

            partials_home = local.get("partials", {})
            partials_away = road.get("partials", {})

            row = {
                "season": f"{year}-{str(year+1)[-2:]}",
                "season_code": season_code,
                "year": year,
                "round": g.get("round"),
                "date": g.get("date"),
                "phase": g.get("phaseType", {}).get("alias", ""),
                "home_team": local_club.get("name", ""),
                "home_code": local_club.get("code", ""),
                "away_team": road_club.get("name", ""),
                "away_code": road_club.get("code", ""),
                "home_score": local.get("score"),
                "away_score": road.get("score"),
                "home_q1": partials_home.get("partials1"),
                "home_q2": partials_home.get("partials2"),
                "home_q3": partials_home.get("partials3"),
                "home_q4": partials_home.get("partials4"),
                "away_q1": partials_away.get("partials1"),
                "away_q2": partials_away.get("partials2"),
                "away_q3": partials_away.get("partials3"),
                "away_q4": partials_away.get("partials4"),
            }
            all_games.append(row)

    except Exception as e:
        print(f"  Error: {e}", flush=True)

    time.sleep(1.5)

df = pd.DataFrame(all_games)
if len(df) > 0:
    df["home_win"] = (df["home_score"] > df["away_score"]).astype(int)
    df.to_csv(OUT_DIR / "euroleague_games.csv", index=False)
    print(f"\nSaved {len(df)} games to data/euroleague_games.csv")
    print(f"Seasons: {df['year'].nunique()}")
    print(f"Home win%: {df['home_win'].mean()*100:.1f}%")
else:
    print("No data retrieved.")
