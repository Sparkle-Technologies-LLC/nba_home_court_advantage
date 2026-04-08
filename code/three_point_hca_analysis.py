"""
Analysis: Has the 3-point revolution contributed to the decline of home court advantage?
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats as scipy_stats
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
df = pd.read_csv(OUT_DIR / "all_games.csv")

reg = df[df["SEASON_TYPE"] == "Regular Season"].copy()
reg["IS_HOME"] = reg["MATCHUP"].str.contains(" vs. ")
reg["WIN"] = (reg["WL"] == "W").astype(int)
reg["SEASON_START"] = reg["SEASON"].str[:4].astype(int)
reg["THREE_RATE"] = reg["FG3A"] / reg["FGA"]

home = reg[reg["IS_HOME"]]
away = reg[~reg["IS_HOME"]]

# Per-season aggregates
seasons = sorted(reg["SEASON_START"].unique())
sdata = []
for yr in seasons:
    h = home[home["SEASON_START"] == yr]
    a = away[away["SEASON_START"] == yr]
    r_all = reg[reg["SEASON_START"] == yr]
    sdata.append({
        "year": yr,
        "home_wp": h["WIN"].mean() * 100,
        "avg_3pa": r_all["FG3A"].mean(),
        "avg_3rate": r_all["THREE_RATE"].mean() * 100,
        "pct_pts_from_3": (r_all["FG3M"] * 3).sum() / r_all["PTS"].sum() * 100,
        "fg_gap": (h["FG_PCT"].mean() - a["FG_PCT"].mean()) * 100,
        "three_gap": (h["FG3_PCT"].mean() - a["FG3_PCT"].mean()) * 100,
        "fta_gap": h["FTA"].mean() - a["FTA"].mean(),
        "home_3pct": h["FG3_PCT"].mean() * 100,
        "away_3pct": a["FG3_PCT"].mean() * 100,
        "home_fgpct": h["FG_PCT"].mean() * 100,
        "away_fgpct": a["FG_PCT"].mean() * 100,
    })
sdf = pd.DataFrame(sdata)

# Per team-season for scatter
h_ts = home.groupby(["TEAM_ABBREVIATION", "SEASON", "SEASON_START"]).agg(
    home_wp=("WIN", "mean"), home_3rate=("THREE_RATE", "mean"),
    home_3a=("FG3A", "mean"), home_3pct=("FG3_PCT", "mean"),
).reset_index()
a_ts = away.groupby(["TEAM_ABBREVIATION", "SEASON", "SEASON_START"]).agg(
    away_wp=("WIN", "mean"), away_3rate=("THREE_RATE", "mean"),
    away_3a=("FG3A", "mean"), away_3pct=("FG3_PCT", "mean"),
).reset_index()
ts = h_ts.merge(a_ts, on=["TEAM_ABBREVIATION", "SEASON", "SEASON_START"])
ts["hca"] = (ts["home_wp"] - ts["away_wp"]) * 100
ts["avg_3rate"] = (ts["home_3rate"] + ts["away_3rate"]) / 2 * 100
ts["three_pct_diff"] = (ts["home_3pct"] - ts["away_3pct"]) * 100

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 24))
fig.suptitle("The 3-Point Revolution & Home Court Advantage",
             fontsize=21, fontweight="bold", y=0.99)

# --- Panel 1: Dual axis - 3PA rate and Home Win% over time ---
ax1 = fig.add_subplot(3, 2, (1, 2))
color1, color2 = "#1f77b4", "#d62728"

ax1.bar(sdf["year"], sdf["home_wp"], color=color1, alpha=0.6, width=0.8, label="Home Win %")
ax1.set_ylabel("Home Win %", fontsize=13, color=color1)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_ylim(50, 70)
ax1.tick_params(axis="y", labelcolor=color1)

ax1b = ax1.twinx()
ax1b.plot(sdf["year"], sdf["avg_3pa"], color=color2, linewidth=3, marker="o", markersize=4)
ax1b.set_ylabel("3-Point Attempts Per Game", fontsize=13, color=color2)
ax1b.tick_params(axis="y", labelcolor=color2)

r_val = scipy_stats.pearsonr(sdf["avg_3pa"], sdf["home_wp"])[0]
ax1.set_title(f"3-Point Volume vs Home Win % Over Time  (r = {r_val:.2f})",
              fontsize=15, fontweight="bold")
ax1.set_xticks(range(1983, 2026, 3))
ax1.tick_params(axis="x", rotation=45)

# --- Panel 2: Shooting gaps (FG% and 3P%) home vs away ---
ax2 = fig.add_subplot(3, 2, 3)
fg_smooth = sdf["fg_gap"].rolling(3, min_periods=2, center=True).mean()
three_smooth = sdf["three_gap"].rolling(3, min_periods=2, center=True).mean()

ax2.plot(sdf["year"], fg_smooth, color="#2ca02c", linewidth=2.5, label="Overall FG% gap (Home-Away)")
ax2.plot(sdf["year"], three_smooth, color="#ff7f0e", linewidth=2.5, label="3P% gap (Home-Away)")
ax2.axhline(y=0, color="gray", linewidth=1, linestyle=":")
ax2.set_ylabel("Percentage point gap", fontsize=12)
ax2.set_title("Home Shooting Advantage: Overall FG% vs 3P%", fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.set_xticks(range(1983, 2026, 5))
ax2.tick_params(axis="x", rotation=45)
ax2.annotate("Overall FG% gap\nshrinking steadily",
             xy=(2020, fg_smooth.iloc[-3]),
             xytext=(2008, 0.3),
             arrowprops=dict(arrowstyle="->"), fontsize=10)

# --- Panel 3: FTA gap over time ---
ax3 = fig.add_subplot(3, 2, 4)
fta_smooth = sdf["fta_gap"].rolling(3, min_periods=2, center=True).mean()
ax3.fill_between(sdf["year"], 0, fta_smooth, alpha=0.3, color="#9467bd")
ax3.plot(sdf["year"], fta_smooth, color="#9467bd", linewidth=2.5)
ax3.axhline(y=0, color="gray", linewidth=1, linestyle=":")
ax3.set_ylabel("FTA difference (Home - Away)", fontsize=12)
ax3.set_title("Free Throw Attempt Advantage at Home\n(Most crowd-influenced stat)", fontsize=14, fontweight="bold")
ax3.set_xticks(range(1983, 2026, 5))
ax3.tick_params(axis="x", rotation=45)
ax3.annotate("As 3s replace drives,\nfewer FTA = less crowd effect",
             xy=(2018, fta_smooth.iloc[-5]),
             xytext=(2005, 2.2),
             arrowprops=dict(arrowstyle="->"), fontsize=10)

# --- Panel 4: Share of points from 3 vs FG% gap ---
ax4 = fig.add_subplot(3, 2, 5)
ax4.scatter(sdf["pct_pts_from_3"], sdf["fg_gap"],
            c=sdf["year"], cmap="viridis", s=70, edgecolors="black", linewidth=0.5, zorder=5)
r_val2 = scipy_stats.pearsonr(sdf["pct_pts_from_3"], sdf["fg_gap"])[0]
# Trend line
z = np.polyfit(sdf["pct_pts_from_3"], sdf["fg_gap"], 1)
p = np.poly1d(z)
xr = np.linspace(sdf["pct_pts_from_3"].min(), sdf["pct_pts_from_3"].max(), 100)
ax4.plot(xr, p(xr), color="#d62728", linewidth=2, linestyle="--")
ax4.set_xlabel("% of Points from 3-Pointers", fontsize=12)
ax4.set_ylabel("Home FG% Advantage (pp)", fontsize=12)
ax4.set_title(f"More 3s = Smaller Home Shooting Edge  (r = {r_val2:.2f})", fontsize=14, fontweight="bold")
cb = plt.colorbar(ax4.collections[0], ax=ax4, label="Season")

# --- Panel 5: Team-level scatter (modern era) - 3P reliance vs HCA ---
ax5 = fig.add_subplot(3, 2, 6)
modern = ts[ts["SEASON_START"] >= 2015]
ax5.scatter(modern["avg_3rate"], modern["hca"],
            alpha=0.3, s=30, c="#1f77b4", edgecolors="none")

# Bin and show trend
modern["three_bin"] = pd.cut(modern["avg_3rate"], bins=8)
binned = modern.groupby("three_bin", observed=True).agg(
    x=("avg_3rate", "mean"), y=("hca", "mean"), n=("hca", "count")
).dropna()
ax5.plot(binned["x"], binned["y"], color="#d62728", linewidth=3, marker="s",
         markersize=8, label="Binned average", zorder=10)

ax5.axhline(y=0, color="gray", linewidth=1, linestyle=":")
ax5.set_xlabel("3-Point Rate (% of FGA that are 3PA)", fontsize=12)
ax5.set_ylabel("Home Court Advantage (Home W% - Away W%, pp)", fontsize=12)
ax5.set_title("Team-Level: 3P Reliance vs HCA (2015-25)", fontsize=14, fontweight="bold")
ax5.legend(fontsize=10)

r_team = scipy_stats.pearsonr(modern["avg_3rate"], modern["hca"])[0]
ax5.text(0.05, 0.05, f"r = {r_team:.2f} (n={len(modern)} team-seasons)",
         transform=ax5.transAxes, fontsize=11, fontweight="bold",
         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

plt.tight_layout(rect=[0, 0.02, 1, 0.96])
fig.savefig(OUT_DIR / "three_point_hca_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/three_point_hca_analysis.png")
plt.close()
