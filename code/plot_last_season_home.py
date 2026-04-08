"""
Plot home win rate for each team for the 2024-25 season.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
df = pd.read_csv(OUT_DIR / "all_games.csv")

reg = df[(df["SEASON_TYPE"] == "Regular Season") & (df["SEASON"] == "2024-25")]
home = reg[reg["MATCHUP"].str.contains(" vs. ")]

stats = home.groupby(["TEAM_ABBREVIATION", "TEAM_NAME"]).agg(
    wins=("WL", lambda x: (x == "W").sum()),
    games=("WL", "count"),
).reset_index()
stats["win_pct"] = stats["wins"] / stats["games"]
stats["losses"] = stats["games"] - stats["wins"]
stats = stats.sort_values("win_pct", ascending=True).reset_index(drop=True)

league_avg = stats["wins"].sum() / stats["games"].sum()

# --- Team colors (approximate) ---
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

# --- Plot ---
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(14, 12))

colors = [TEAM_COLORS.get(t, "#888888") for t in stats["TEAM_ABBREVIATION"]]
bars = ax.barh(
    range(len(stats)), stats["win_pct"] * 100,
    color=colors, edgecolor="white", linewidth=0.8, height=0.75, alpha=0.9,
)

# Labels: team name + record
labels = [
    f"{row['TEAM_NAME']} ({int(row['wins'])}-{int(row['losses'])})"
    for _, row in stats.iterrows()
]
ax.set_yticks(range(len(stats)))
ax.set_yticklabels(labels, fontsize=10)

# League average line
ax.axvline(x=league_avg * 100, color="#d62728", linewidth=2, linestyle="--",
           label=f"League Avg: {league_avg*100:.1f}%")

# 50% line
ax.axvline(x=50, color="gray", linewidth=1, linestyle=":")

# Value labels on bars
for i, (_, row) in enumerate(stats.iterrows()):
    pct = row["win_pct"] * 100
    ax.text(pct + 0.8, i, f"{pct:.1f}%", va="center", fontsize=9, fontweight="bold")

ax.set_xlabel("Home Win %", fontsize=13)
ax.set_xlim(0, 85)
ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.set_title("Home Win Rate by Team — 2024-25 Regular Season", fontsize=17, fontweight="bold")
ax.legend(fontsize=12, loc="lower right")

plt.tight_layout()
fig.savefig(OUT_DIR / "home_win_rate_2024_25.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/home_win_rate_2024_25.png")
plt.close()
