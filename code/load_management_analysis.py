"""
Analysis: Has load management on back-to-backs contributed to the decline in home court advantage?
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
reg["WIN"] = (reg["WL"] == "W").astype(int)
reg["GAME_DATE"] = pd.to_datetime(reg["GAME_DATE"])
reg["SEASON_START"] = reg["SEASON"].str[:4].astype(int)

reg = reg.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"])
reg["PREV_DATE"] = reg.groupby("TEAM_ABBREVIATION")["GAME_DATE"].shift(1)
reg["PREV_SEASON"] = reg.groupby("TEAM_ABBREVIATION")["SEASON"].shift(1)
reg["DAYS_REST"] = (reg["GAME_DATE"] - reg["PREV_DATE"]).dt.days
reg.loc[reg["SEASON"] != reg["PREV_SEASON"], "DAYS_REST"] = np.nan
reg["IS_B2B"] = reg["DAYS_REST"] == 1

# Match home/away pairs
home = reg[reg["IS_HOME"]].copy()
away = reg[~reg["IS_HOME"]].copy()
games = home[["GAME_ID", "TEAM_ABBREVIATION", "WIN", "PTS", "SEASON_START", "IS_B2B"]].merge(
    away[["GAME_ID", "TEAM_ABBREVIATION", "PTS", "IS_B2B"]],
    on="GAME_ID", suffixes=("_home", "_away"),
)

# ---------- Per-season stats ----------
seasons = sorted(games["SEASON_START"].unique())
rows = []
for yr in seasons:
    yg = games[games["SEASON_START"] == yr]
    both_rest = yg[(~yg["IS_B2B_home"]) & (~yg["IS_B2B_away"])]
    vis_b2b = yg[(~yg["IS_B2B_home"]) & (yg["IS_B2B_away"])]
    home_b2b = yg[(yg["IS_B2B_home"]) & (~yg["IS_B2B_away"])]
    both_b2b = yg[(yg["IS_B2B_home"]) & (yg["IS_B2B_away"])]

    rows.append({
        "year": yr,
        "total": len(yg),
        "home_wp_all": yg["WIN"].mean() * 100,
        # Scenario frequencies
        "pct_both_rest": len(both_rest) / len(yg) * 100,
        "pct_vis_b2b": len(vis_b2b) / len(yg) * 100,
        "pct_home_b2b": len(home_b2b) / len(yg) * 100,
        "pct_both_b2b": len(both_b2b) / len(yg) * 100,
        # Win rates per scenario
        "wp_both_rest": both_rest["WIN"].mean() * 100 if len(both_rest) > 0 else np.nan,
        "wp_vis_b2b": vis_b2b["WIN"].mean() * 100 if len(vis_b2b) > 0 else np.nan,
        "wp_home_b2b": home_b2b["WIN"].mean() * 100 if len(home_b2b) > 0 else np.nan,
        "wp_both_b2b": both_b2b["WIN"].mean() * 100 if len(both_b2b) > 0 else np.nan,
        # Counts
        "n_home_b2b": len(home_b2b),
        "n_vis_b2b": len(vis_b2b),
        # Points
        "home_pts_b2b": home[
            (home["SEASON_START"] == yr) & (home["IS_B2B"])
        ]["PTS"].mean() if len(home[(home["SEASON_START"] == yr) & (home["IS_B2B"])]) > 0 else np.nan,
        "home_pts_rest": home[
            (home["SEASON_START"] == yr) & (~home["IS_B2B"])
        ]["PTS"].mean() if len(home[(home["SEASON_START"] == yr) & (~home["IS_B2B"])]) > 0 else np.nan,
    })

sdf = pd.DataFrame(rows)
sdf["home_b2b_penalty"] = sdf["wp_home_b2b"] - sdf["wp_both_rest"]
sdf["pts_b2b_drop"] = sdf["home_pts_b2b"] - sdf["home_pts_rest"]

# Counterfactual: what would HCA be if schedule stayed like 1983-99?
old_freqs = sdf[sdf["year"] <= 1999][["pct_both_rest", "pct_vis_b2b", "pct_home_b2b", "pct_both_b2b"]].mean() / 100
sdf["counterfactual"] = (
    old_freqs["pct_both_rest"] * sdf["wp_both_rest"]
    + old_freqs["pct_vis_b2b"] * sdf["wp_vis_b2b"]
    + old_freqs["pct_home_b2b"] * sdf["wp_home_b2b"]
    + old_freqs["pct_both_b2b"] * sdf["wp_both_b2b"]
)

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 22))
fig.suptitle("Load Management & Back-to-Backs:\nImpact on Home Court Advantage",
             fontsize=20, fontweight="bold", y=0.99)

# --- Panel 1: Stacked area - B2B scenario frequency over time ---
ax1 = fig.add_subplot(3, 2, (1, 2))
x = sdf["year"]
ax1.stackplot(x,
              sdf["pct_both_rest"], sdf["pct_vis_b2b"],
              sdf["pct_home_b2b"], sdf["pct_both_b2b"],
              labels=["Both Rested", "Visitor on B2B", "Home on B2B", "Both on B2B"],
              colors=["#2ca02c", "#ff7f0e", "#d62728", "#9467bd"], alpha=0.8)
ax1.set_ylabel("% of Games", fontsize=12)
ax1.set_title("How the Schedule Has Changed: B2B Game Frequency", fontsize=14, fontweight="bold")
ax1.legend(loc="upper right", fontsize=10)
ax1.set_ylim(0, 100)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_xticks(range(1983, 2026, 3))
ax1.tick_params(axis="x", rotation=45)

# Annotate the shift
ax1.annotate("Visitor B2B games\ndropped from ~25% to ~17%",
             xy=(2018, 85), fontsize=10, color="#ff7f0e", fontweight="bold",
             ha="center")

# --- Panel 2: Home win% by scenario over time (3yr rolling) ---
ax2 = fig.add_subplot(3, 2, 3)
for col, label, color in [
    ("wp_vis_b2b", "Visitor on B2B (best for home)", "#ff7f0e"),
    ("wp_both_b2b", "Both on B2B", "#9467bd"),
    ("wp_both_rest", "Both Rested", "#2ca02c"),
    ("wp_home_b2b", "Home on B2B (worst for home)", "#d62728"),
]:
    smoothed = sdf[col].rolling(3, min_periods=2, center=True).mean()
    ax2.plot(x, smoothed, label=label, color=color, linewidth=2.5)

ax2.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax2.set_ylabel("Home Win %", fontsize=12)
ax2.set_title("Home Win % by Rest Scenario (3yr rolling)", fontsize=14, fontweight="bold")
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.legend(fontsize=9, loc="upper right")
ax2.set_ylim(40, 75)
ax2.set_xticks(range(1983, 2026, 5))
ax2.tick_params(axis="x", rotation=45)

# --- Panel 3: Home B2B penalty over time ---
ax3 = fig.add_subplot(3, 2, 4)
penalty_smooth = sdf["home_b2b_penalty"].rolling(5, min_periods=3, center=True).mean()
ax3.fill_between(x, 0, penalty_smooth, where=penalty_smooth < 0,
                 color="#d62728", alpha=0.3, label="Home B2B penalty")
ax3.fill_between(x, 0, penalty_smooth, where=penalty_smooth >= 0,
                 color="#2ca02c", alpha=0.3)
ax3.plot(x, penalty_smooth, color="#d62728", linewidth=2)
ax3.axhline(y=0, color="gray", linewidth=1)
ax3.set_ylabel("Win% difference (pp)", fontsize=12)
ax3.set_title("Home Team B2B Penalty vs Rested Games\n(5yr rolling avg)",
              fontsize=14, fontweight="bold")
ax3.set_xticks(range(1983, 2026, 5))
ax3.tick_params(axis="x", rotation=45)
ax3.annotate("Load management era:\npenalty grows larger",
             xy=(2021, penalty_smooth.iloc[-5] if len(penalty_smooth) > 5 else -5),
             xytext=(2010, -8),
             arrowprops=dict(arrowstyle="->", color="black"),
             fontsize=10, fontweight="bold")

# --- Panel 4: Points drop on home B2B ---
ax4 = fig.add_subplot(3, 2, 5)
pts_smooth = sdf["pts_b2b_drop"].rolling(5, min_periods=3, center=True).mean()
ax4.bar(x, sdf["pts_b2b_drop"], color=np.where(sdf["pts_b2b_drop"] < 0, "#d62728", "#2ca02c"),
        alpha=0.4, width=0.8)
ax4.plot(x, pts_smooth, color="#d62728", linewidth=2.5, label="5yr rolling avg")
ax4.axhline(y=0, color="gray", linewidth=1)
ax4.set_ylabel("Points difference", fontsize=12)
ax4.set_title("Home Team Scoring Drop on B2B vs Rested", fontsize=14, fontweight="bold")
ax4.set_xticks(range(1983, 2026, 5))
ax4.tick_params(axis="x", rotation=45)
ax4.legend(fontsize=10)

# --- Panel 5: Counterfactual - actual vs old-schedule HCA ---
ax5 = fig.add_subplot(3, 2, 6)
actual_smooth = sdf["home_wp_all"].rolling(3, min_periods=2, center=True).mean()
counter_smooth = sdf["counterfactual"].rolling(3, min_periods=2, center=True).mean()

ax5.plot(x, actual_smooth, color="#1f77b4", linewidth=2.5, label="Actual Home Win%")
ax5.plot(x, counter_smooth, color="#ff7f0e", linewidth=2.5, linestyle="--",
         label="If schedule stayed like 1983-99")
ax5.fill_between(x, actual_smooth, counter_smooth,
                 where=counter_smooth > actual_smooth,
                 color="#ff7f0e", alpha=0.2, label="Schedule effect")
ax5.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax5.set_ylabel("Home Win %", fontsize=12)
ax5.set_title("Actual vs Counterfactual:\nWhat if the old B2B schedule remained?",
              fontsize=14, fontweight="bold")
ax5.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax5.legend(fontsize=10)
ax5.set_xticks(range(1983, 2026, 5))
ax5.tick_params(axis="x", rotation=45)

plt.tight_layout(rect=[0, 0.02, 1, 0.96])
fig.savefig(OUT_DIR / "load_management_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/load_management_analysis.png")
plt.close()
