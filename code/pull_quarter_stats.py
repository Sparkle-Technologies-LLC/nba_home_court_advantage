"""
Pull quarter-level team shooting stats (home vs away) for each season.
Uses leaguedashteamstats with Period and Location filters.

Run: python pull_quarter_stats.py
Saves: data/quarter_stats.csv
"""

import requests
import time
import pandas as pd
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
OUT_DIR.mkdir(exist_ok=True)

session = requests.Session()
session.headers.update({
    "Host": "stats.nba.com",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
})

URL = "https://stats.nba.com/stats/leaguedashteamstats"
START_YEAR = 1996  # quarter data more reliable from 1996+
END_YEAR = 2025

all_rows = []

for year in range(START_YEAR, END_YEAR + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"

    for period in [0, 1, 2, 3, 4]:  # 0 = full game, 1-4 = quarters
        for location in ["Home", "Road"]:
            print(f"  {season_str} Q{period} {location}...", flush=True)

            params = {
                "Season": season_str,
                "SeasonType": "Regular Season",
                "PerMode": "PerGame",
                "MeasureType": "Base",
                "LeagueID": "00",
                "Period": period,
                "Location": location,
            }

            success = False
            for attempt in range(3):
                try:
                    resp = session.get(URL, params=params, timeout=120)
                    if resp.status_code == 200:
                        data = resp.json()
                        headers = data["resultSets"][0]["headers"]
                        rows = data["resultSets"][0]["rowSet"]
                        df = pd.DataFrame(rows, columns=headers)
                        df["SEASON"] = season_str
                        df["SEASON_START"] = year
                        df["PERIOD"] = period
                        df["LOCATION"] = location
                        all_rows.append(df)
                        success = True
                        break
                    else:
                        print(f"    HTTP {resp.status_code}", flush=True)
                        time.sleep(8)
                except Exception as e:
                    print(f"    Error: {str(e)[:60]}", flush=True)
                    time.sleep(8 * (attempt + 1))

            if not success:
                print(f"    FAILED", flush=True)

            time.sleep(1.5)

    print(f"Done: {season_str}", flush=True)

if all_rows:
    result = pd.concat(all_rows, ignore_index=True)
    result.to_csv(OUT_DIR / "quarter_stats.csv", index=False)
    print(f"\nSaved {len(result)} rows to data/quarter_stats.csv")
else:
    print("No data retrieved.")
