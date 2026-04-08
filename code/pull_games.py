"""
Pull game-by-game NBA data for every season available from nba_api
and save to the data/ subdirectory as CSV files.
"""

import os
import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
}

START_YEAR = 1946
END_YEAR = 2025

# Check what we already have
existing = set()
for f in os.listdir(DATA_DIR):
    if f.startswith("games_") and f.endswith(".csv"):
        # games_1996_97.csv -> check if it has both regular + playoffs
        existing.add(f)


def fetch_with_retry(season_str, season_type, max_retries=3):
    for attempt in range(max_retries):
        try:
            finder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season_str,
                season_type_nullable=season_type,
                league_id_nullable="00",
                headers=HEADERS,
                timeout=60,
            )
            df = finder.get_data_frames()[0]
            return df
        except Exception as e:
            wait = 3 * (attempt + 1)
            print(f"    Retry {attempt+1}/{max_retries} for {season_str} {season_type}: {e}")
            time.sleep(wait)
    return None


all_games = []

for year in range(START_YEAR, END_YEAR + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"
    fname = f"games_{season_str.replace('-', '_')}.csv"

    # Skip seasons we already have with data
    fpath = os.path.join(DATA_DIR, fname)
    if os.path.exists(fpath):
        df_existing = pd.read_csv(fpath)
        if len(df_existing) > 0:
            print(f"[SKIP] {season_str} - already have {len(df_existing)} rows")
            all_games.append(df_existing)
            continue

    print(f"Fetching season {season_str}...")

    season_frames = []

    for stype in ["Regular Season", "Playoffs"]:
        df = fetch_with_retry(season_str, stype)
        if df is not None and len(df) > 0:
            df["SEASON"] = season_str
            df["SEASON_TYPE"] = stype
            season_frames.append(df)
            print(f"  {stype}: {len(df)} team-game rows")
        else:
            print(f"  {stype}: no data")
        time.sleep(1.0)

    if season_frames:
        sdf = pd.concat(season_frames, ignore_index=True)
        sdf.to_csv(fpath, index=False)
        all_games.append(sdf)

    time.sleep(1.0)

if all_games:
    df = pd.concat(all_games, ignore_index=True)
    print(f"\nTotal rows: {len(df)}")
    print(f"Seasons: {df['SEASON'].nunique()}")
    print(f"Unique games: {df['GAME_ID'].nunique()}")

    full_path = os.path.join(DATA_DIR, "all_games.csv")
    df.to_csv(full_path, index=False)
    print(f"Saved: {full_path}")
else:
    print("No data retrieved.")
