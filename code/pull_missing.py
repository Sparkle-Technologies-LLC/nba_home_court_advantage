"""
Fill in missing seasons and missing playoff data.
Uses longer delays and retries to avoid rate limiting.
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
}

START_YEAR = 1946
END_YEAR = 2025


def fetch(season_str, season_type, max_retries=4):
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
            wait = 5 * (attempt + 1)
            print(f"    Retry {attempt+1}/{max_retries}: {e}")
            time.sleep(wait)
    return None


# Build list of what we need
needs = []
for year in range(START_YEAR, END_YEAR + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"
    fname = f"games_{season_str.replace('-', '_')}.csv"
    fpath = os.path.join(DATA_DIR, fname)

    if os.path.exists(fpath):
        df = pd.read_csv(fpath)
        has_reg = "Regular Season" in df["SEASON_TYPE"].values if "SEASON_TYPE" in df.columns else False
        has_play = "Playoffs" in df["SEASON_TYPE"].values if "SEASON_TYPE" in df.columns else False
        if not has_play:
            needs.append((year, season_str, fpath, "playoffs_only", df))
    else:
        needs.append((year, season_str, fpath, "full", None))

print(f"Need to fetch: {len(needs)} seasons")
for n in needs:
    print(f"  {n[1]}: {n[3]}")

updated = 0
for year, season_str, fpath, mode, existing_df in needs:
    print(f"\nFetching {season_str} ({mode})...")

    if mode == "full":
        frames = []
        for stype in ["Regular Season", "Playoffs"]:
            df = fetch(season_str, stype)
            if df is not None and len(df) > 0:
                df["SEASON"] = season_str
                df["SEASON_TYPE"] = stype
                frames.append(df)
                print(f"  {stype}: {len(df)} rows")
            else:
                print(f"  {stype}: no data")
            time.sleep(2.0)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined.to_csv(fpath, index=False)
            updated += 1
        time.sleep(2.0)

    elif mode == "playoffs_only":
        df = fetch(season_str, "Playoffs")
        if df is not None and len(df) > 0:
            df["SEASON"] = season_str
            df["SEASON_TYPE"] = "Playoffs"
            combined = pd.concat([existing_df, df], ignore_index=True)
            combined.to_csv(fpath, index=False)
            print(f"  Playoffs: {len(df)} rows (added to existing {len(existing_df)})")
            updated += 1
        else:
            print(f"  Playoffs: no data")
        time.sleep(2.0)

print(f"\nUpdated {updated} season files")

# Rebuild all_games.csv
print("\nRebuilding all_games.csv...")
all_frames = []
for f in sorted(os.listdir(DATA_DIR)):
    if f.startswith("games_") and f.endswith(".csv"):
        all_frames.append(pd.read_csv(os.path.join(DATA_DIR, f)))

if all_frames:
    df_all = pd.concat(all_frames, ignore_index=True)
    df_all.to_csv(os.path.join(DATA_DIR, "all_games.csv"), index=False)
    print(f"Total: {len(df_all)} rows, {df_all['SEASON'].nunique()} seasons, {df_all['GAME_ID'].nunique()} unique games")
