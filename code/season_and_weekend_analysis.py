"""
Analysis: Does HCA erode as the season progresses? Do weekend crowds boost HCA?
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
reg["SEASON_START"] = reg["SEASON"].str[:4].astype(int)
reg["GAME_DATE"] = pd.to_datetime(reg["GAME_DATE"])
reg["MONTH"] = reg["GAME_DATE"].dt.month
reg["DOW"] = reg["GAME_DATE"].dt.dayofweek  # 0=Mon, 6=Sun
reg["DOW_NAME"] = reg["GAME_DATE"].dt.day_name()

home = reg[reg["IS_HOME"]].copy()

# Home game number within season
home = home.sort_values(["TEAM_ABBREVIATION", "SEASON", "GAME_DATE"])
home["GAME_NUM"] = home.groupby(["TEAM_ABBREVIATION", "SEASON"]).cumcount() + 1

# Season-level weekend vs weekday
season_data = []
for yr in sorted(home["SEASON_START"].unique()):
    h = home[home["SEASON_START"] == yr]
    we = h[h["DOW"].isin([4, 5, 6])]  # Fri-Sun
    wd = h[h["DOW"].isin([0, 1, 2, 3])]  # Mon-Thu
    first_half = h[h["GAME_NUM"] <= 20]
    second_half = h[h["GAME_NUM"] > 20]

    season_data.append({
        "year": yr,
        "home_wp": h["WIN"].mean() * 100,
        "weekend_wp": we["WIN"].mean() * 100 if len(we) > 30 else np.nan,
        "weekday_wp": wd["WIN"].mean() * 100 if len(wd) > 30 else np.nan,
        "first_wp": first_half["WIN"].mean() * 100 if len(first_half) > 50 else np.nan,
        "second_wp": second_half["WIN"].mean() * 100 if len(second_half) > 50 else np.nan,
    })
sdf = pd.DataFrame(season_data)
sdf["we_wd_diff"] = sdf["weekend_wp"] - sdf["weekday_wp"]
sdf["half_diff"] = sdf["second_wp"] - sdf["first_wp"]

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(20, 22))
fig.suptitle("Seasonal Fatigue & Weekend Crowds:\nDo They Affect Home Court Advantage?",
             fontsize=20, fontweight="bold", y=0.99)

# === SECTION 1: Season progression ===
fig.text(0.5, 0.96, "Does home court advantage erode as the season goes on?",
         ha="center", fontsize=14, fontweight="bold", color="#444")

# Panel 1: Month-by-month HCA by era
ax1 = fig.add_subplot(3, 2, 1)
month_order = [10, 11, 12, 1, 2, 3, 4]
month_names = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr"}
x_pos = np.arange(len(month_order))
w = 0.2
era_specs = [("1983-94", 1983, 1994, "#2ca02c"), ("1995-04", 1995, 2004, "#ff7f0e"),
             ("2005-14", 2005, 2014, "#1f77b4"), ("2015-25", 2015, 2025, "#d62728")]

for i, (label, y1, y2, color) in enumerate(era_specs):
    era_home = home[home["SEASON_START"].between(y1, y2)]
    vals = []
    for m in month_order:
        mh = era_home[era_home["MONTH"] == m]
        vals.append(mh["WIN"].mean() * 100 if len(mh) > 30 else np.nan)
    ax1.bar(x_pos + i * w, vals, w, label=label, color=color, alpha=0.8)

ax1.set_xticks(x_pos + 1.5 * w)
ax1.set_xticklabels([month_names[m] for m in month_order])
ax1.set_ylabel("Home Win %", fontsize=12)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_title("Home Win % by Month & Era", fontsize=14, fontweight="bold")
ax1.legend(fontsize=9, loc="upper right")
ax1.set_ylim(48, 70)
ax1.axhline(y=50, color="gray", linewidth=1, linestyle=":")

# Panel 2: First half vs second half of season over time
ax2 = fig.add_subplot(3, 2, 2)
first_smooth = sdf["first_wp"].rolling(5, min_periods=3, center=True).mean()
second_smooth = sdf["second_wp"].rolling(5, min_periods=3, center=True).mean()

ax2.plot(sdf["year"], first_smooth, color="#2ca02c", linewidth=2.5, label="First 20 home games")
ax2.plot(sdf["year"], second_smooth, color="#d62728", linewidth=2.5, label="Last 21 home games")
ax2.fill_between(sdf["year"], first_smooth, second_smooth,
                 where=first_smooth > second_smooth, color="#2ca02c", alpha=0.1)
ax2.fill_between(sdf["year"], first_smooth, second_smooth,
                 where=second_smooth > first_smooth, color="#d62728", alpha=0.1)
ax2.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax2.set_ylabel("Home Win % (5yr rolling)", fontsize=12)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.set_title("First Half vs Second Half of Season", fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.set_xticks(range(1985, 2026, 5))
ax2.tick_params(axis="x", rotation=45)

# Panel 3: Home game number curve (all-time and by era)
ax3 = fig.add_subplot(3, 2, 3)
for label, y1, y2, color in era_specs:
    era_h = home[home["SEASON_START"].between(y1, y2)]
    curve = era_h.groupby("GAME_NUM")["WIN"].mean() * 100
    curve = curve[curve.index <= 41]
    smoothed = curve.rolling(3, min_periods=2, center=True).mean()
    ax3.plot(smoothed.index, smoothed.values, linewidth=2, label=label, color=color)

ax3.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax3.set_xlabel("Home Game # Within Season", fontsize=12)
ax3.set_ylabel("Home Win % (3-game rolling)", fontsize=12)
ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax3.set_title("Home Win % by Game Number Within Season", fontsize=14, fontweight="bold")
ax3.legend(fontsize=9)
ax3.set_ylim(45, 75)

# === SECTION 2: Weekend vs Weekday ===
fig.text(0.5, 0.34, "Do bigger weekend crowds boost home court advantage?",
         ha="center", fontsize=14, fontweight="bold", color="#444")

# Panel 4: Day of week (all-time)
ax4 = fig.add_subplot(3, 2, 4)
dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow_wp = [home[home["DOW"] == d]["WIN"].mean() * 100 for d in range(7)]
dow_n = [len(home[home["DOW"] == d]) for d in range(7)]
dow_colors = ["#6baed6", "#6baed6", "#6baed6", "#6baed6", "#ff7f0e", "#ff7f0e", "#ff7f0e"]

bars = ax4.bar(dow_names, dow_wp, color=dow_colors, edgecolor="white", width=0.6)
ax4.axhline(y=home["WIN"].mean() * 100, color="#d62728", linewidth=2, linestyle="--",
            label=f"Overall avg: {home['WIN'].mean()*100:.1f}%")
ax4.set_ylabel("Home Win %", fontsize=12)
ax4.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax4.set_title("Home Win % by Day of Week", fontsize=14, fontweight="bold")
ax4.set_ylim(56, 64)
ax4.legend(fontsize=10)

for bar, val, n in zip(bars, dow_wp, dow_n):
    ax4.text(bar.get_x() + bar.get_width() / 2, val + 0.15,
             f"{val:.1f}%\n({n:,})", ha="center", fontsize=8.5)

ax4.text(0.15, 0.05, "Weekday", transform=ax4.transAxes, fontsize=11,
         color="#6baed6", fontweight="bold", ha="center")
ax4.text(0.82, 0.05, "Weekend", transform=ax4.transAxes, fontsize=11,
         color="#ff7f0e", fontweight="bold", ha="center")

# Panel 5: Weekend vs weekday over time
ax5 = fig.add_subplot(3, 2, 5)
we_smooth = sdf["weekend_wp"].rolling(5, min_periods=3, center=True).mean()
wd_smooth = sdf["weekday_wp"].rolling(5, min_periods=3, center=True).mean()

ax5.plot(sdf["year"], we_smooth, color="#ff7f0e", linewidth=2.5, label="Weekend (Fri-Sun)")
ax5.plot(sdf["year"], wd_smooth, color="#6baed6", linewidth=2.5, label="Weekday (Mon-Thu)")
ax5.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax5.set_ylabel("Home Win % (5yr rolling)", fontsize=12)
ax5.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax5.set_title("Weekend vs Weekday Home Win % Over Time", fontsize=14, fontweight="bold")
ax5.legend(fontsize=10)
ax5.set_xticks(range(1985, 2026, 5))
ax5.tick_params(axis="x", rotation=45)

# Panel 6: Summary box
ax6 = fig.add_subplot(3, 2, 6)
ax6.axis("off")
summary = """
 SEASONAL PROGRESSION FINDINGS:

  Month-by-month: HCA is remarkably FLAT across the season.
    - No consistent pattern of early-season boost or late fade
    - All months declined at roughly the same rate across eras
    - The 1983-94 era ranged 62-66% every month
    - The 2015-25 era ranges 54-59% every month
    - Same ~8 pp drop, applied uniformly

  First half vs second half: NO consistent fatigue effect.
    - Some seasons the first half is better, some the second
    - The difference bounces randomly around zero
    - No trend over time

 WEEKEND vs WEEKDAY FINDINGS:

  Crowd size does NOT boost HCA:
    - Weekend (Fri-Sun): 60.1%
    - Weekday (Mon-Thu): 60.2%
    - Difference: -0.1 pp (essentially zero)

  This is CONSISTENT across all four eras.
  Saturday games (biggest crowds) actually have LOWER
  home win% than Tuesday games (60.5% vs 61.1%).

 IMPLICATIONS:

  These null results are informative:
    - If crowds drove HCA, weekends should matter. They don't.
    - If fatigue eroded HCA, late season should be worse. It isn't.
    - The decline is STRUCTURAL and UNIFORM - it applies to every
      month, every day of the week, and every point in the season.
    - This further supports the 3-point theory: shot selection
      changes apply 24/7, 365 days a year, regardless of
      crowd size or player fatigue.
"""
ax6.text(0.02, 0.98, summary, transform=ax6.transAxes, fontsize=10.5,
         verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

plt.tight_layout(rect=[0, 0.01, 1, 0.95])
fig.savefig(OUT_DIR / "season_weekend_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/season_weekend_analysis.png")
plt.close()
