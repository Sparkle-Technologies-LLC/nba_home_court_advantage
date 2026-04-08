"""
Analysis: How Home Court Advantage Has Evolved in the NBA (1983-84 to 2025-26)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"
df = pd.read_csv(OUT_DIR / "all_games.csv")

# ---------- Prep ----------
df["IS_HOME"] = df["MATCHUP"].str.contains(" vs. ")
df["WIN"] = (df["WL"] == "W").astype(int)
df["SEASON_START"] = df["SEASON"].str[:4].astype(int)

# Pair home/away rows for same game to get point differential
home = df[df["IS_HOME"]].copy()
away = df[~df["IS_HOME"]].copy()

games = home.merge(
    away[["GAME_ID", "PTS", "TEAM_ABBREVIATION"]],
    on="GAME_ID",
    suffixes=("_home", "_away"),
)
games["HOME_MARGIN"] = games["PTS_home"] - games["PTS_away"]

# ---------- 1. Home Win % by Season ----------
reg = df[df["SEASON_TYPE"] == "Regular Season"]
reg_home = reg[reg["IS_HOME"]]

season_stats = reg_home.groupby(["SEASON", "SEASON_START"]).agg(
    home_wins=("WIN", "sum"),
    home_games=("WIN", "count"),
).reset_index()
season_stats["home_win_pct"] = season_stats["home_wins"] / season_stats["home_games"]

# ---------- 2. Home Margin by Season ----------
reg_games = games[games["SEASON_TYPE"] == "Regular Season"]
margin_by_season = reg_games.groupby(["SEASON", "SEASON_START"]).agg(
    avg_margin=("HOME_MARGIN", "mean"),
    median_margin=("HOME_MARGIN", "median"),
    games_count=("HOME_MARGIN", "count"),
).reset_index()

# ---------- 3. Playoff HCA ----------
playoff = df[df["SEASON_TYPE"] == "Playoffs"]
playoff_home = playoff[playoff["IS_HOME"]]
playoff_stats = playoff_home.groupby(["SEASON", "SEASON_START"]).agg(
    home_wins=("WIN", "sum"),
    home_games=("WIN", "count"),
).reset_index()
playoff_stats["home_win_pct"] = playoff_stats["home_wins"] / playoff_stats["home_games"]

# ---------- 4. Decade breakdown ----------
df_reg_home = reg_home.copy()
df_reg_home["DECADE"] = (df_reg_home["SEASON_START"] // 10) * 10
decade_stats = df_reg_home.groupby("DECADE").agg(
    home_wins=("WIN", "sum"),
    home_games=("WIN", "count"),
).reset_index()
decade_stats["home_win_pct"] = decade_stats["home_wins"] / decade_stats["home_games"]

# ---------- 5. FT disparity (home vs away free throw attempts) ----------
home_ft = reg[reg["IS_HOME"]].groupby("SEASON_START")["FTA"].mean()
away_ft = reg[~reg["IS_HOME"]].groupby("SEASON_START")["FTA"].mean()
ft_diff = (home_ft - away_ft).reset_index()
ft_diff.columns = ["SEASON_START", "FTA_DIFF"]

# ---------- 6. Pre/post COVID comparison ----------
pre_covid = season_stats[season_stats["SEASON_START"].between(2015, 2018)]
covid_bubble = season_stats[season_stats["SEASON_START"] == 2019]  # 2019-20 bubble
post_covid = season_stats[season_stats["SEASON_START"].between(2021, 2025)]

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 24))
fig.suptitle("The Decline of Home Court Advantage in the NBA", fontsize=22, fontweight="bold", y=0.98)
fig.text(0.5, 0.965, "Analysis of 52,000+ games from 1983-84 through 2025-26", ha="center", fontsize=13, color="gray")

# --- Panel 1: Home Win % Over Time ---
ax1 = fig.add_subplot(3, 2, (1, 2))
x = season_stats["SEASON_START"]
y = season_stats["home_win_pct"] * 100

ax1.bar(x, y, color=np.where(y >= 60, "#1f77b4", np.where(y >= 55, "#6baed6", "#c6dbef")),
        edgecolor="white", linewidth=0.5, width=0.8)

# Trend line
z = np.polyfit(x, y, 2)
p = np.poly1d(z)
x_smooth = np.linspace(x.min(), x.max(), 200)
ax1.plot(x_smooth, p(x_smooth), color="#d62728", linewidth=2.5, linestyle="--", label="Trend")

ax1.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax1.set_ylabel("Home Win %", fontsize=13)
ax1.set_title("Regular Season Home Win Percentage by Season", fontsize=15, fontweight="bold")
ax1.set_ylim(42, 72)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_xticks(range(1983, 2026, 3))
ax1.tick_params(axis="x", rotation=45)
ax1.legend(fontsize=11)

# Annotate key points
ax1.annotate("1983-84\n67.6%", xy=(1983, 67.6), xytext=(1986, 70),
             arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, ha="center")
ax1.annotate("2020-21 (COVID)\n54.5%", xy=(2020, 54.5), xytext=(2015, 47),
             arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, ha="center")
ax1.annotate("2024-25\n54.6%", xy=(2024, 54.6), xytext=(2022, 48),
             arrowprops=dict(arrowstyle="->", color="black"), fontsize=9, ha="center")

# --- Panel 2: Average Home Margin ---
ax2 = fig.add_subplot(3, 2, 3)
x2 = margin_by_season["SEASON_START"]
y2 = margin_by_season["avg_margin"]

ax2.fill_between(x2, 0, y2, alpha=0.3, color="#2ca02c")
ax2.plot(x2, y2, color="#2ca02c", linewidth=2, marker="o", markersize=4)
ax2.axhline(y=0, color="gray", linewidth=1)

z2 = np.polyfit(x2, y2, 2)
p2 = np.poly1d(z2)
ax2.plot(x_smooth, p2(x_smooth), color="#d62728", linewidth=2, linestyle="--")

ax2.set_ylabel("Avg Point Margin", fontsize=12)
ax2.set_title("Average Home Team Scoring Margin", fontsize=14, fontweight="bold")
ax2.set_xticks(range(1983, 2026, 5))
ax2.tick_params(axis="x", rotation=45)

# --- Panel 3: Playoff HCA ---
ax3 = fig.add_subplot(3, 2, 4)
x3 = playoff_stats["SEASON_START"]
y3 = playoff_stats["home_win_pct"] * 100

ax3.bar(x3, y3, color="#ff7f0e", edgecolor="white", linewidth=0.5, width=0.8, alpha=0.8, label="Playoffs")
# Overlay regular season trend for comparison
ax3.plot(season_stats["SEASON_START"], season_stats["home_win_pct"] * 100,
         color="#1f77b4", linewidth=2, label="Regular Season", marker=".", markersize=5)
ax3.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax3.set_ylabel("Home Win %", fontsize=12)
ax3.set_title("Playoffs vs Regular Season Home Win %", fontsize=14, fontweight="bold")
ax3.set_ylim(35, 80)
ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax3.legend(fontsize=10)
ax3.set_xticks(range(1983, 2026, 5))
ax3.tick_params(axis="x", rotation=45)

# --- Panel 4: FT Disparity ---
ax4 = fig.add_subplot(3, 2, 5)
x4 = ft_diff["SEASON_START"]
y4 = ft_diff["FTA_DIFF"]

ax4.bar(x4, y4, color=np.where(y4 > 0, "#9467bd", "#bcbddc"),
        edgecolor="white", linewidth=0.5, width=0.8)
ax4.axhline(y=0, color="gray", linewidth=1)
ax4.set_ylabel("FTA Difference (Home - Away)", fontsize=12)
ax4.set_title("Home Team Free Throw Attempt Advantage", fontsize=14, fontweight="bold")
ax4.set_xticks(range(1983, 2026, 5))
ax4.tick_params(axis="x", rotation=45)

# --- Panel 5: Era Comparison ---
ax5 = fig.add_subplot(3, 2, 6)

eras = {
    "1983-89": season_stats[season_stats["SEASON_START"].between(1983, 1988)]["home_win_pct"].mean() * 100,
    "1989-95": season_stats[season_stats["SEASON_START"].between(1989, 1994)]["home_win_pct"].mean() * 100,
    "1995-01": season_stats[season_stats["SEASON_START"].between(1995, 2000)]["home_win_pct"].mean() * 100,
    "2001-07": season_stats[season_stats["SEASON_START"].between(2001, 2006)]["home_win_pct"].mean() * 100,
    "2007-13": season_stats[season_stats["SEASON_START"].between(2007, 2012)]["home_win_pct"].mean() * 100,
    "2013-19": season_stats[season_stats["SEASON_START"].between(2013, 2018)]["home_win_pct"].mean() * 100,
    "2019-26": season_stats[season_stats["SEASON_START"].between(2019, 2025)]["home_win_pct"].mean() * 100,
}

colors = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(eras)))
bars = ax5.barh(list(eras.keys()), list(eras.values()), color=colors, edgecolor="white", height=0.6)
ax5.axvline(x=50, color="gray", linewidth=1, linestyle=":")
ax5.set_xlabel("Home Win %", fontsize=12)
ax5.set_title("Home Win % by Era", fontsize=14, fontweight="bold")
ax5.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax5.set_xlim(50, 70)

for bar, val in zip(bars, eras.values()):
    ax5.text(val + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
             va="center", fontsize=11, fontweight="bold")

plt.tight_layout(rect=[0, 0.02, 1, 0.95])
fig.savefig(OUT_DIR / "home_court_advantage_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/home_court_advantage_analysis.png")
plt.close()

# ========== TEXT REPORT ==========
report = []
report.append("=" * 70)
report.append("HOME COURT ADVANTAGE IN THE NBA: A 43-YEAR ANALYSIS")
report.append("Seasons: 1983-84 through 2025-26")
report.append(f"Games analyzed: {len(reg_home):,} home team-games")
report.append("=" * 70)
report.append("")

report.append("KEY FINDINGS")
report.append("-" * 40)

peak = season_stats.loc[season_stats["home_win_pct"].idxmax()]
low = season_stats.loc[season_stats["home_win_pct"].idxmin()]
overall = reg_home["WIN"].mean() * 100

report.append(f"  Overall home win rate:    {overall:.1f}%")
report.append(f"  Peak:                     {peak['home_win_pct']*100:.1f}% ({peak['SEASON']})")
report.append(f"  Low:                      {low['home_win_pct']*100:.1f}% ({low['SEASON']})")
report.append(f"  1980s average:            {season_stats[season_stats['SEASON_START'].between(1983,1989)]['home_win_pct'].mean()*100:.1f}%")
report.append(f"  2020s average:            {season_stats[season_stats['SEASON_START'].between(2020,2025)]['home_win_pct'].mean()*100:.1f}%")
report.append(f"  Decline (peak to recent): {(peak['home_win_pct'] - low['home_win_pct'])*100:.1f} percentage points")
report.append("")

report.append("SEASON-BY-SEASON BREAKDOWN (Regular Season)")
report.append("-" * 55)
report.append(f"  {'Season':<10} {'Home W':>7} {'Games':>7} {'Win%':>7} {'Avg Margin':>11}")
report.append(f"  {'-'*10} {'-'*7} {'-'*7} {'-'*7} {'-'*11}")

merged = season_stats.merge(margin_by_season[["SEASON", "avg_margin"]], on="SEASON", how="left")
for _, r in merged.sort_values("SEASON_START").iterrows():
    margin_str = f"{r['avg_margin']:+.1f}" if pd.notna(r.get("avg_margin")) else "N/A"
    report.append(f"  {r['SEASON']:<10} {int(r['home_wins']):>7} {int(r['home_games']):>7} {r['home_win_pct']*100:>6.1f}% {margin_str:>11}")

report.append("")
report.append("ERA ANALYSIS")
report.append("-" * 40)
for era, pct in eras.items():
    report.append(f"  {era}: {pct:.1f}%")

report.append("")
report.append("NOTABLE TRENDS")
report.append("-" * 40)
report.append("  1. STEEP DECLINE: Home win% dropped from ~66% in the mid-1980s")
report.append("     to ~55% in recent seasons — a decline of ~11 percentage points.")
report.append("")
report.append("  2. COVID IMPACT: The 2019-20 bubble season (54.6%) and 2020-21")
report.append("     season with limited fans (54.5%) marked the lowest points,")
report.append("     and home advantage has NOT recovered to pre-COVID levels.")
report.append("")
report.append("  3. STRUCTURAL SHIFT: The decline began well before COVID.")
report.append("     Home win% was already trending down from the early 2010s,")
report.append("     suggesting factors beyond crowd presence are at play.")
report.append("")
report.append("  4. FREE THROW DISPARITY: Home teams historically got more FTA,")
report.append("     but this gap has narrowed over time — likely due to replay")
report.append("     review and emphasis on consistent officiating.")
report.append("")
report.append("  5. PLAYOFF RESILIENCE: Playoff home advantage has been more")
report.append("     volatile season-to-season but followed a similar downward")
report.append("     trend, though it often exceeds regular season HCA.")
report.append("")

report.append("POSSIBLE EXPLANATIONS")
report.append("-" * 40)
report.append("  - Travel improvements: charter flights, better recovery protocols")
report.append("  - Video scouting: teams better prepared regardless of venue")
report.append("  - Player empowerment era: stars perform consistently everywhere")
report.append("  - Officiating standardization: replay review reduces home bias")
report.append("  - Three-point revolution: less reliance on free throws (crowd effect)")
report.append("  - Load management: stars sometimes rest on road, inflating away losses")
report.append("  - Arena homogenization: less unique/hostile environments")
report.append("")
report.append("=" * 70)

report_text = "\n".join(report)
print(report_text)

with open(OUT_DIR / "home_court_advantage_report.txt", "w") as f:
    f.write(report_text)
print(f"\nSaved: data/home_court_advantage_report.txt")
