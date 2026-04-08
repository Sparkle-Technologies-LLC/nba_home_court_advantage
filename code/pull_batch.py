"""
Pull missing NBA data in small batches.
Usage: python pull_batch.py START_YEAR END_YEAR
"""

import os
import sys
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
}

start = int(sys.argv[1])
end = int(sys.argv[2])
mode = sys.argv[3] if len(sys.argv) > 3 else "full"  # "full" or "playoffs"


def fetch(season_str, season_type):
    for attempt in range(3):
        try:
            finder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season_str,
                season_type_nullable=season_type,
                league_id_nullable="00",
                headers=HEADERS,
                timeout=60,
            )
            return finder.get_data_frames()[0]
        except Exception as e:
            print(f"    attempt {attempt+1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


for year in range(start, end + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"
    fname = f"games_{season_str.replace('-', '_')}.csv"
    fpath = os.path.join(DATA_DIR, fname)

    if mode == "full" and not os.path.exists(fpath):
        print(f"Fetching {season_str}...", flush=True)
        frames = []
        for stype in ["Regular Season", "Playoffs"]:
            df = fetch(season_str, stype)
            if df is not None and len(df) > 0:
                df["SEASON"] = season_str
                df["SEASON_TYPE"] = stype
                frames.append(df)
                print(f"  {stype}: {len(df)}", flush=True)
            else:
                print(f"  {stype}: none", flush=True)
            time.sleep(2)
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(fpath, index=False)
        time.sleep(2)

    elif mode == "playoffs" and os.path.exists(fpath):
        existing = pd.read_csv(fpath)
        if "Playoffs" not in existing["SEASON_TYPE"].values:
            print(f"Fetching playoffs for {season_str}...", flush=True)
            df = fetch(season_str, "Playoffs")
            if df is not None and len(df) > 0:
                df["SEASON"] = season_str
                df["SEASON_TYPE"] = "Playoffs"
                combined = pd.concat([existing, df], ignore_index=True)
                combined.to_csv(fpath, index=False)
                print(f"  Playoffs: {len(df)}", flush=True)
            else:
                print(f"  Playoffs: none", flush=True)
            time.sleep(2)

print("Done!", flush=True)
