"""
Pull all NBA game data using direct requests with session management.
More reliable than nba_api's built-in request handling.
"""

import os
import json
import time
import requests
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

START_YEAR = 1983
END_YEAR = 2025
DELAY = 3.0

session = requests.Session()
session.headers.update({
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
})


def fetch_games(season_str, season_type):
    url = "https://stats.nba.com/stats/leaguegamefinder"
    params = {
        "PlayerOrTeam": "T",
        "LeagueID": "00",
        "Season": season_str,
        "SeasonType": season_type,
    }
    for attempt in range(4):
        try:
            resp = session.get(url, params=params, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                headers = data["resultSets"][0]["headers"]
                rows = data["resultSets"][0]["rowSet"]
                if rows:
                    return pd.DataFrame(rows, columns=headers)
                return pd.DataFrame()
            else:
                print(f"    HTTP {resp.status_code}", flush=True)
                time.sleep(10 * (attempt + 1))
        except Exception as e:
            print(f"    retry {attempt+1}: {str(e)[:70]}", flush=True)
            time.sleep(10 * (attempt + 1))
    return None


for year in range(START_YEAR, END_YEAR + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"
    fname = f"games_{season_str.replace('-', '_')}.csv"
    fpath = os.path.join(DATA_DIR, fname)

    # Check existing
    if os.path.exists(fpath):
        existing = pd.read_csv(fpath)
        has_playoffs = "Playoffs" in existing["SEASON_TYPE"].values
        if has_playoffs:
            print(f"[SKIP] {season_str} ({len(existing)} rows)", flush=True)
            continue
        # Need playoffs
        print(f"[+PLAYOFFS] {season_str}...", flush=True)
        pdf = fetch_games(season_str, "Playoffs")
        if pdf is not None and len(pdf) > 0:
            pdf["SEASON"] = season_str
            pdf["SEASON_TYPE"] = "Playoffs"
            combined = pd.concat([existing, pdf], ignore_index=True)
            combined.to_csv(fpath, index=False)
            print(f"  +{len(pdf)} playoff rows", flush=True)
        else:
            print(f"  no playoff data", flush=True)
        time.sleep(DELAY)
        continue

    # Full fetch
    print(f"[FULL] {season_str}...", flush=True)
    frames = []
    for stype in ["Regular Season", "Playoffs"]:
        df = fetch_games(season_str, stype)
        if df is not None and len(df) > 0:
            df["SEASON"] = season_str
            df["SEASON_TYPE"] = stype
            frames.append(df)
            print(f"  {stype}: {len(df)}", flush=True)
        else:
            print(f"  {stype}: none", flush=True)
        time.sleep(DELAY)

    if frames:
        pd.concat(frames, ignore_index=True).to_csv(fpath, index=False)
    time.sleep(DELAY)

# Rebuild all_games.csv
print("\nRebuilding all_games.csv...", flush=True)
all_frames = []
for f in sorted(os.listdir(DATA_DIR)):
    if f.startswith("games_") and f.endswith(".csv"):
        all_frames.append(pd.read_csv(os.path.join(DATA_DIR, f)))

if all_frames:
    df_all = pd.concat(all_frames, ignore_index=True)
    df_all.to_csv(os.path.join(DATA_DIR, "all_games.csv"), index=False)
    print(f"\nTotal: {len(df_all)} rows, {df_all['SEASON'].nunique()} seasons, {df_all['GAME_ID'].nunique()} games", flush=True)
print("DONE", flush=True)
