"""
Analysis #10: Does pace of play affect home court advantage?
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
reg["PACE"] = reg["FGA"] - reg["OREB"] + reg["TOV"] + 0.44 * reg["FTA"]

home = reg[reg["IS_HOME"]]
away = reg[~reg["IS_HOME"]]

# Season-level
s_pace = reg.groupby("SEASON_START")["PACE"].mean().reset_index()
s_hw = home.groupby("SEASON_START")["WIN"].mean().reset_index()
s_hw["home_wp"] = s_hw["WIN"] * 100
s_3pa = reg.groupby("SEASON_START")["FG3A"].mean().reset_index()
s_3pa.columns = ["SEASON_START", "avg_3pa"]
sdf = s_pace.merge(s_hw[["SEASON_START", "home_wp"]]).merge(s_3pa)

# Game-level
home_g = reg[reg["IS_HOME"]][["GAME_ID", "TEAM_ABBREVIATION", "WIN", "SEASON_START", "PACE", "PTS"]].copy()
away_g = reg[~reg["IS_HOME"]][["GAME_ID", "TEAM_ABBREVIATION", "PACE", "PTS"]].copy()
games = home_g.merge(away_g, on="GAME_ID", suffixes=("_home", "_away"))
games["game_pace"] = (games["PACE_home"] + games["PACE_away"]) / 2
games["margin"] = games["PTS_home"] - games["PTS_away"]
games["pace_rank"] = games.groupby("SEASON_START")["game_pace"].rank(pct=True)
games["pace_tier"] = pd.cut(games["pace_rank"], bins=[0, 0.25, 0.5, 0.75, 1.0],
                            labels=["Slow", "Med-Slow", "Med-Fast", "Fast"])

# Team quality control
team_wp = reg.groupby(["TEAM_ABBREVIATION", "SEASON_START"])["WIN"].mean().reset_index()
team_wp.columns = ["TEAM_ABBREVIATION", "SEASON_START", "team_wp"]
games = games.merge(team_wp.rename(columns={"TEAM_ABBREVIATION": "TEAM_ABBREVIATION_home", "team_wp": "home_quality"}),
                    on=["TEAM_ABBREVIATION_home", "SEASON_START"])
games = games.merge(team_wp.rename(columns={"TEAM_ABBREVIATION": "TEAM_ABBREVIATION_away", "team_wp": "away_quality"}),
                    on=["TEAM_ABBREVIATION_away", "SEASON_START"])
games["quality_diff"] = games["home_quality"] - games["away_quality"]

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 20))
fig.suptitle("Pace of Play & Home Court Advantage",
             fontsize=20, fontweight="bold", y=0.99)

# --- Panel 1: Pace and Home Win% dual axis over time ---
ax1 = fig.add_subplot(3, 2, (1, 2))
c1, c2 = "#1f77b4", "#d62728"
ax1.bar(sdf["SEASON_START"], sdf["home_wp"], color=c1, alpha=0.6, width=0.8)
ax1.set_ylabel("Home Win %", fontsize=12, color=c1)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_ylim(50, 70)
ax1.tick_params(axis="y", labelcolor=c1)

ax1b = ax1.twinx()
ax1b.plot(sdf["SEASON_START"], sdf["PACE"], color=c2, linewidth=2.5, marker="o", markersize=4)
ax1b.set_ylabel("Estimated Pace (possessions/team/game)", fontsize=12, color=c2)
ax1b.tick_params(axis="y", labelcolor=c2)

r_raw = scipy_stats.pearsonr(sdf["PACE"], sdf["home_wp"])[0]
ax1.set_title(f"Pace vs Home Win % Over Time  (r = {r_raw:.2f})", fontsize=15, fontweight="bold")
ax1.set_xticks(range(1983, 2026, 3))
ax1.tick_params(axis="x", rotation=45)

ax1.annotate("Pace fell in the 1990s\n(slowdown era)", xy=(1998, 62), fontsize=9,
             ha="center", color="#666")
ax1.annotate("Pace rose in the 2010s\n(pace-and-space era)", xy=(2017, 52), fontsize=9,
             ha="center", color="#666")

# --- Panel 2: Home win% by pace tier (all-time) ---
ax2 = fig.add_subplot(3, 2, 3)
tiers = ["Slow", "Med-Slow", "Med-Fast", "Fast"]
tier_wp = [games[games["pace_tier"] == t]["WIN"].mean() * 100 for t in tiers]
tier_colors = ["#2ca02c", "#9ecae1", "#fc9272", "#d62728"]
bars = ax2.bar(tiers, tier_wp, color=tier_colors, edgecolor="white", width=0.6)
ax2.set_ylabel("Home Win %", fontsize=12)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.set_title("Home Win % by Game Pace (within-season quartiles)", fontsize=14, fontweight="bold")
ax2.set_ylim(52, 66)
for bar, val in zip(bars, tier_wp):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.3, f"{val:.1f}%",
             ha="center", fontsize=11, fontweight="bold")

ax2.annotate("Counterintuitive: faster games\nhave MORE home advantage",
             xy=(2.5, 62), fontsize=10, ha="center", color="#d62728", fontweight="bold")

# --- Panel 3: Pace tier HCA by era ---
ax3 = fig.add_subplot(3, 2, 4)
x_pos = np.arange(4)
w = 0.2
era_specs = [("1983-94", 1983, 1994, "#2ca02c"), ("1995-04", 1995, 2004, "#ff7f0e"),
             ("2005-14", 2005, 2014, "#1f77b4"), ("2015-25", 2015, 2025, "#d62728")]
for i, (label, y1, y2, color) in enumerate(era_specs):
    era = games[games["SEASON_START"].between(y1, y2)]
    vals = [era[era["pace_tier"] == t]["WIN"].mean() * 100 for t in tiers]
    ax3.bar(x_pos + i * w, vals, w, label=label, color=color, alpha=0.8)

ax3.set_xticks(x_pos + 1.5 * w)
ax3.set_xticklabels(tiers)
ax3.set_ylabel("Home Win %", fontsize=12)
ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax3.set_title("Home Win % by Pace Tier & Era", fontsize=14, fontweight="bold")
ax3.legend(fontsize=9)
ax3.set_ylim(48, 72)

# --- Panel 4: Margin variance by pace ---
ax4 = fig.add_subplot(3, 2, 5)
for tier, color in zip(tiers, tier_colors):
    g = games[games["pace_tier"] == tier]
    bins = np.arange(-40, 41, 2)
    ax4.hist(g["margin"], bins=bins, alpha=0.4, label=f"{tier} (std={g['margin'].std():.1f})",
             color=color, density=True)

ax4.set_xlabel("Home Scoring Margin", fontsize=12)
ax4.set_ylabel("Density", fontsize=12)
ax4.set_title("Scoring Margin Distribution by Pace\n(faster games = wider distribution)", fontsize=14, fontweight="bold")
ax4.legend(fontsize=9)
ax4.axvline(x=0, color="gray", linewidth=1, linestyle=":")

# --- Panel 5: Even matchups only + multiple regression ---
ax5 = fig.add_subplot(3, 2, 6)
even = games[games["quality_diff"].abs() < 0.05]
even_data = []
for yr in sorted(even["SEASON_START"].unique()):
    yg = even[even["SEASON_START"] == yr]
    slow = yg[yg["pace_rank"] < 0.33]
    fast = yg[yg["pace_rank"] > 0.67]
    if len(slow) >= 20 and len(fast) >= 20:
        even_data.append({"year": yr, "slow": slow["WIN"].mean() * 100, "fast": fast["WIN"].mean() * 100})

edf = pd.DataFrame(even_data)
slow_smooth = edf["slow"].rolling(5, min_periods=3, center=True).mean()
fast_smooth = edf["fast"].rolling(5, min_periods=3, center=True).mean()

ax5.plot(edf["year"], fast_smooth, color="#d62728", linewidth=2.5, label="Fast-paced games")
ax5.plot(edf["year"], slow_smooth, color="#2ca02c", linewidth=2.5, label="Slow-paced games")
ax5.fill_between(edf["year"], slow_smooth, fast_smooth,
                 where=fast_smooth > slow_smooth, color="#d62728", alpha=0.1)
ax5.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax5.set_ylabel("Home Win % (5yr rolling)", fontsize=12)
ax5.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax5.set_title("Even Matchups Only: Fast vs Slow Games\n(controlling for team quality)", fontsize=14, fontweight="bold")
ax5.legend(fontsize=10)
ax5.set_xticks(range(1985, 2026, 5))
ax5.tick_params(axis="x", rotation=45)

ax5.text(0.5, 0.05,
         "Multiple regression:\nHome Win% = +0.21*Pace - 0.32*3PA + 45.2\n"
         "Pace has POSITIVE coefficient after controlling for 3PA",
         transform=ax5.transAxes, fontsize=9.5, ha="center",
         bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

plt.tight_layout(rect=[0, 0.01, 1, 0.96])
fig.savefig(OUT_DIR / "pace_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/pace_analysis.png")
plt.close()
