"""
Chart: Decomposing the home team's scoring edge into 2P%, 3P%, and FTA channels over time.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
df = pd.read_csv(OUT_DIR / "all_games.csv")

reg = df[df["SEASON_TYPE"] == "Regular Season"].copy()
reg["IS_HOME"] = reg["MATCHUP"].str.contains(" vs. ")
reg["SEASON_START"] = reg["SEASON"].str[:4].astype(int)

home = reg[reg["IS_HOME"]]
away = reg[~reg["IS_HOME"]]

rows = []
for yr in sorted(reg["SEASON_START"].unique()):
    h = home[home["SEASON_START"] == yr]
    a = away[away["SEASON_START"] == yr]

    h_2pct = ((h["FGM"] - h["FG3M"]) / (h["FGA"] - h["FG3A"])).mean()
    a_2pct = ((a["FGM"] - a["FG3M"]) / (a["FGA"] - a["FG3A"])).mean()
    h_2pa = (h["FGA"] - h["FG3A"]).mean()
    a_2pa = (a["FGA"] - a["FG3A"]).mean()
    avg_2pa = (h_2pa + a_2pa) / 2

    h_3pct = h["FG3_PCT"].mean()
    a_3pct = a["FG3_PCT"].mean()
    avg_3pa = (h["FG3A"].mean() + a["FG3A"].mean()) / 2

    fta_gap = h["FTA"].mean() - a["FTA"].mean()
    ft_pct = (h["FTM"].sum() + a["FTM"].sum()) / (h["FTA"].sum() + a["FTA"].sum())

    pts_2p = (h_2pct - a_2pct) * avg_2pa * 2
    pts_3p = (h_3pct - a_3pct) * avg_3pa * 3
    pts_fta = fta_gap * ft_pct

    rows.append({
        "year": yr,
        "pts_2p": pts_2p,
        "pts_3p": pts_3p,
        "pts_fta": pts_fta,
        "total": pts_2p + pts_3p + pts_fta,
    })

sdf = pd.DataFrame(rows)

# Smooth
for col in ["pts_2p", "pts_3p", "pts_fta", "total"]:
    sdf[f"{col}_s"] = sdf[col].rolling(3, min_periods=2, center=True).mean()

plt.style.use("seaborn-v0_8-whitegrid")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 14))
fig.suptitle("Decomposing the Home Team's Scoring Edge",
             fontsize=19, fontweight="bold", y=0.98)

# Panel 1: Stacked area
ax1.fill_between(sdf["year"], 0, sdf["pts_2p_s"], alpha=0.7, color="#2ca02c", label="2-Point FG% Edge")
ax1.fill_between(sdf["year"], sdf["pts_2p_s"], sdf["pts_2p_s"] + sdf["pts_fta_s"],
                 alpha=0.7, color="#9467bd", label="Free Throw Advantage")
ax1.fill_between(sdf["year"], sdf["pts_2p_s"] + sdf["pts_fta_s"],
                 sdf["pts_2p_s"] + sdf["pts_fta_s"] + sdf["pts_3p_s"],
                 alpha=0.7, color="#ff7f0e", label="3-Point FG% Edge")
ax1.plot(sdf["year"], sdf["total_s"], color="black", linewidth=2.5, label="Total Edge")
ax1.axhline(y=0, color="gray", linewidth=1)
ax1.set_ylabel("Home Team Scoring Edge (points per game)", fontsize=13)
ax1.set_title("Where the Home Advantage Comes From — and Where It Went",
              fontsize=15, fontweight="bold")
ax1.legend(fontsize=11, loc="upper right")
ax1.set_xticks(range(1983, 2026, 3))
ax1.tick_params(axis="x", rotation=45)
ax1.set_ylim(0, 5.5)

ax1.annotate("2P% edge was worth\n+2.4 pts in the 1980s",
             xy=(1988, 2.0), xytext=(1993, 4.5),
             arrowprops=dict(arrowstyle="->", color="#2ca02c"),
             fontsize=10, color="#2ca02c", fontweight="bold")
ax1.annotate("Now just +1.0 pts",
             xy=(2023, 0.8), xytext=(2015, 0.3),
             arrowprops=dict(arrowstyle="->", color="#2ca02c"),
             fontsize=10, color="#2ca02c", fontweight="bold")

# Panel 2: Each channel as a line
ax2.plot(sdf["year"], sdf["pts_2p_s"], color="#2ca02c", linewidth=2.5, label="2-Point FG% Edge")
ax2.plot(sdf["year"], sdf["pts_fta_s"], color="#9467bd", linewidth=2.5, label="Free Throw Advantage")
ax2.plot(sdf["year"], sdf["pts_3p_s"], color="#ff7f0e", linewidth=2.5, label="3-Point FG% Edge")
ax2.plot(sdf["year"], sdf["total_s"], color="black", linewidth=2.5, linestyle="--", label="Total Edge")
ax2.axhline(y=0, color="gray", linewidth=1)
ax2.set_ylabel("Points per game", fontsize=13)
ax2.set_xlabel("Season", fontsize=12)
ax2.set_title("Three Channels of Home Advantage (3yr rolling avg)", fontsize=15, fontweight="bold")
ax2.legend(fontsize=11)
ax2.set_xticks(range(1983, 2026, 3))
ax2.tick_params(axis="x", rotation=45)
ax2.set_ylim(-0.5, 5.5)

ax2.annotate("3P% edge is growing\nbut can't offset the losses",
             xy=(2022, sdf[sdf["year"]==2022]["pts_3p_s"].values[0]),
             xytext=(2010, 2.0),
             arrowprops=dict(arrowstyle="->", color="#ff7f0e"),
             fontsize=10, color="#ff7f0e", fontweight="bold")

plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.subplots_adjust(hspace=0.35)
fig.savefig(OUT_DIR / "scoring_edge_breakdown.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/scoring_edge_breakdown.png")
plt.close()
