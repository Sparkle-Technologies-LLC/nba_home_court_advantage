"""
Plot the difference between home win % and away win % for each team in 2024-25.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
df = pd.read_csv(OUT_DIR / "all_games.csv")

reg = df[(df["SEASON_TYPE"] == "Regular Season") & (df["SEASON"] == "2024-25")]
reg["IS_HOME"] = reg["MATCHUP"].str.contains(" vs. ")
reg["WIN"] = (reg["WL"] == "W").astype(int)

home = reg[reg["IS_HOME"]].groupby(["TEAM_ABBREVIATION", "TEAM_NAME"]).agg(
    home_w=("WIN", "sum"), home_g=("WIN", "count")
).reset_index()
home["home_pct"] = home["home_w"] / home["home_g"]

away = reg[~reg["IS_HOME"]].groupby(["TEAM_ABBREVIATION", "TEAM_NAME"]).agg(
    away_w=("WIN", "sum"), away_g=("WIN", "count")
).reset_index()
away["away_pct"] = away["away_w"] / away["away_g"]

stats = home.merge(away, on=["TEAM_ABBREVIATION", "TEAM_NAME"])
stats["diff"] = (stats["home_pct"] - stats["away_pct"]) * 100
stats["home_rec"] = stats.apply(lambda r: f"{int(r['home_w'])}-{int(r['home_g']-r['home_w'])}", axis=1)
stats["away_rec"] = stats.apply(lambda r: f"{int(r['away_w'])}-{int(r['away_g']-r['away_w'])}", axis=1)
stats = stats.sort_values("diff", ascending=True).reset_index(drop=True)

TEAM_COLORS = {
    "ATL": "#E03A3E", "BKN": "#000000", "BOS": "#007A33", "CHA": "#1D1160",
    "CHI": "#CE1141", "CLE": "#860038", "DAL": "#00538C", "DEN": "#0E2240",
    "DET": "#C8102E", "GSW": "#1D428A", "HOU": "#CE1141", "IND": "#002D62",
    "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9", "MIA": "#98002E",
    "MIL": "#00471B", "MIN": "#0C2340", "NOP": "#0C2340", "NYK": "#006BB6",
    "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#1D1160",
    "POR": "#E03A3E", "SAC": "#5A2D81", "SAS": "#C4CED4", "TOR": "#CE1141",
    "UTA": "#002B5C", "WAS": "#002B5C",
}

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(14, 12))

colors = [TEAM_COLORS.get(t, "#888888") for t in stats["TEAM_ABBREVIATION"]]
bars = ax.barh(
    range(len(stats)), stats["diff"],
    color=colors, edgecolor="white", linewidth=0.8, height=0.75, alpha=0.9,
)

# Y-axis: team name with home and away records
labels = [
    f"{row['TEAM_NAME']}  (H: {row['home_rec']}  A: {row['away_rec']})"
    for _, row in stats.iterrows()
]
ax.set_yticks(range(len(stats)))
ax.set_yticklabels(labels, fontsize=9.5)

ax.axvline(x=0, color="gray", linewidth=1.2, linestyle="-")

league_avg = stats["diff"].mean()
ax.axvline(x=league_avg, color="#d62728", linewidth=2, linestyle="--",
           label=f"League Avg: {league_avg:+.1f} pp")

# Value labels
for i, (_, row) in enumerate(stats.iterrows()):
    val = row["diff"]
    offset = 1.0 if val >= 0 else -1.0
    ha = "left" if val >= 0 else "right"
    ax.text(val + offset, i, f"{val:+.1f}", va="center", ha=ha,
            fontsize=9, fontweight="bold")

ax.set_xlabel("Home Win % minus Away Win % (percentage points)", fontsize=13)
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f pp"))
ax.set_title("Home Court Advantage by Team — 2024-25 Regular Season\n(Home Win% - Away Win%)",
             fontsize=16, fontweight="bold")
ax.legend(fontsize=12, loc="lower right")

plt.tight_layout()
fig.savefig(OUT_DIR / "home_away_diff_2024_25.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/home_away_diff_2024_25.png")
plt.close()
