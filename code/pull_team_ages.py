"""
Pull minutes-weighted average team age for every season from NBA stats API.
Uses the leaguedashplayerstats endpoint.

Run: python pull_team_ages.py

Saves: data/team_ages.csv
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
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
})

URL = "https://stats.nba.com/stats/leaguedashplayerstats"
START_YEAR = 1983
END_YEAR = 2025

all_rows = []

for year in range(START_YEAR, END_YEAR + 1):
    season_str = f"{year}-{str(year + 1)[-2:]}"
    print(f"Fetching {season_str}...", flush=True)

    params = {
        "Season": season_str,
        "SeasonType": "Regular Season",
        "PerMode": "Totals",
        "MeasureType": "Base",
        "LeagueID": "00",
    }

    success = False
    for attempt in range(4):
        try:
            resp = session.get(URL, params=params, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                headers = data["resultSets"][0]["headers"]
                rows = data["resultSets"][0]["rowSet"]
                df = pd.DataFrame(rows, columns=headers)

                # Compute minutes-weighted average age per team
                df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
                df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce")
                df = df.dropna(subset=["AGE", "MIN"])
                df = df[df["MIN"] > 0]

                team_ages = df.groupby("TEAM_ABBREVIATION").apply(
                    lambda g: pd.Series({
                        "AVG_AGE": (g["AGE"] * g["MIN"]).sum() / g["MIN"].sum(),
                        "SIMPLE_AVG_AGE": g["AGE"].mean(),
                        "TOTAL_MIN": g["MIN"].sum(),
                        "PLAYER_COUNT": len(g),
                    }),
                    include_groups=False,
                ).reset_index()

                team_ages["SEASON"] = season_str
                team_ages["SEASON_START"] = year
                all_rows.append(team_ages)
                print(f"  {len(team_ages)} teams", flush=True)
                success = True
                break
            else:
                print(f"  HTTP {resp.status_code}, retry {attempt+1}", flush=True)
                time.sleep(10 * (attempt + 1))
        except Exception as e:
            print(f"  Error: {str(e)[:60]}, retry {attempt+1}", flush=True)
            time.sleep(10 * (attempt + 1))

    if not success:
        print(f"  FAILED", flush=True)

    time.sleep(3)

if all_rows:
    result = pd.concat(all_rows, ignore_index=True)
    result.to_csv(OUT_DIR / "team_ages.csv", index=False)
    print(f"\nSaved {len(result)} rows to data/team_ages.csv")
    print(f"Seasons: {result['SEASON'].nunique()}")
    print(f"Sample:\n{result.head(10)}")
else:
    print("No data retrieved.")
