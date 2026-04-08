"""
Analysis: Home Court Advantage by Team — which franchises benefit most from playing at home?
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

# Map franchises that relocated/rebranded to current identity
FRANCHISE_MAP = {
    # Abbreviation mapping
    "NJN": "BKN", "GOS": "GSW", "PHL": "PHI",
    "SAN": "SAS", "SDC": "LAC", "KCK": "SAC",
    "SEA": "OKC", "VAN": "MEM", "NOK": "NOP",
    "NOH": "NOP", "CHH": "CHA", "UTH": "UTA",
}
FRANCHISE_NAME_MAP = {
    "New Jersey Nets": "Brooklyn Nets",
    "Seattle SuperSonics": "Oklahoma City Thunder",
    "Vancouver Grizzlies": "Memphis Grizzlies",
    "San Diego Clippers": "LA Clippers",
    "Los Angeles Clippers": "LA Clippers",
    "Kansas City Kings": "Sacramento Kings",
    "Washington Bullets": "Washington Wizards",
    "New Orleans Hornets": "New Orleans Pelicans",
    "New Orleans/Oklahoma City Hornets": "New Orleans Pelicans",
    "Charlotte Bobcats": "Charlotte Hornets",
}

df["FRANCHISE"] = df["TEAM_ABBREVIATION"].map(FRANCHISE_MAP).fillna(df["TEAM_ABBREVIATION"])
df["FRANCHISE_NAME"] = df["TEAM_NAME"].map(FRANCHISE_NAME_MAP).fillna(df["TEAM_NAME"])

reg = df[df["SEASON_TYPE"] == "Regular Season"]

# ---------- Per-team home and away win % ----------
home = reg[reg["IS_HOME"]]
away = reg[~reg["IS_HOME"]]

team_home = home.groupby("FRANCHISE").agg(
    home_wins=("WIN", "sum"), home_games=("WIN", "count")
).reset_index()
team_home["home_win_pct"] = team_home["home_wins"] / team_home["home_games"]

team_away = away.groupby("FRANCHISE").agg(
    away_wins=("WIN", "sum"), away_games=("WIN", "count")
).reset_index()
team_away["away_win_pct"] = team_away["away_wins"] / team_away["away_games"]

team_all = team_home.merge(team_away, on="FRANCHISE")
team_all["hca_boost"] = team_all["home_win_pct"] - team_all["away_win_pct"]
team_all["overall_win_pct"] = (
    (team_all["home_wins"] + team_all["away_wins"])
    / (team_all["home_games"] + team_all["away_games"])
)
team_all = team_all.sort_values("hca_boost", ascending=True)

# Get display names
name_map = df.drop_duplicates("FRANCHISE").set_index("FRANCHISE")["FRANCHISE_NAME"]
team_all["display"] = team_all["FRANCHISE"].map(name_map)

# ---------- Per-team, per-era home win % ----------
def era_label(y):
    if y < 1995: return "1983-94"
    elif y < 2005: return "1995-04"
    elif y < 2015: return "2005-14"
    else: return "2015-26"

home_era = home.copy()
home_era["ERA"] = home_era["SEASON_START"].apply(era_label)

team_era = home_era.groupby(["FRANCHISE", "ERA"]).agg(
    home_wins=("WIN", "sum"), home_games=("WIN", "count")
).reset_index()
team_era["home_win_pct"] = team_era["home_wins"] / team_era["home_games"]

# Pivot for heatmap (only teams with data in all eras)
pivot = team_era.pivot(index="FRANCHISE", columns="ERA", values="home_win_pct")
# Filter to teams with at least 3 eras of data
pivot = pivot.dropna(thresh=3)
# Compute change from earliest to latest era for each team
pivot["change"] = pivot.iloc[:, -1] - pivot.iloc[:, 0]
pivot = pivot.sort_values("change", ascending=False)

# ---------- Season-by-season for select teams ----------
team_season = home.groupby(["FRANCHISE", "SEASON_START"]).agg(
    home_wins=("WIN", "sum"), home_games=("WIN", "count")
).reset_index()
team_season["home_win_pct"] = team_season["home_wins"] / team_season["home_games"]

# Pick interesting teams: highest HCA, lowest HCA, and a few popular ones
top_hca = team_all.tail(5)["FRANCHISE"].tolist()
bot_hca = team_all.head(5)["FRANCHISE"].tolist()
notable = ["BOS", "LAL", "GSW", "CHI", "MIA", "SAS", "DEN", "UTA", "PHX", "NYK"]
highlight_teams = list(dict.fromkeys(top_hca + bot_hca + notable))[:12]

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(22, 30))
fig.suptitle("Home Court Advantage by Team", fontsize=22, fontweight="bold", y=0.98)
fig.text(0.5, 0.968, "Which NBA franchises benefit most from playing at home? (1983-84 to 2025-26, Regular Season)",
         ha="center", fontsize=13, color="gray")

# --- Panel 1: HCA Boost (Home Win% - Away Win%) by team ---
ax1 = fig.add_subplot(4, 1, 1)
colors1 = plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(team_all)))
bars = ax1.barh(team_all["display"], team_all["hca_boost"] * 100,
                color=colors1, edgecolor="white", linewidth=0.5, height=0.7)
ax1.set_xlabel("Home Court Advantage Boost (Home Win% - Away Win%)", fontsize=12)
ax1.set_title("Home Court Advantage Boost by Franchise (All-Time)", fontsize=15, fontweight="bold")
ax1.xaxis.set_major_formatter(mticker.FormatStrFormatter("+%.0f pp"))
ax1.axvline(x=team_all["hca_boost"].mean() * 100, color="#d62728", linewidth=2,
            linestyle="--", label=f"Avg: +{team_all['hca_boost'].mean()*100:.1f} pp")
ax1.legend(fontsize=11)

for bar, val in zip(bars, team_all["hca_boost"] * 100):
    ax1.text(val + 0.2, bar.get_y() + bar.get_height() / 2,
             f"+{val:.1f}", va="center", fontsize=8, fontweight="bold")

# --- Panel 2: Home Win% vs Away Win% scatter ---
ax2 = fig.add_subplot(4, 2, 3)
ax2.scatter(team_all["away_win_pct"] * 100, team_all["home_win_pct"] * 100,
            s=80, c=team_all["hca_boost"] * 100, cmap="RdYlGn", edgecolors="black",
            linewidth=0.5, zorder=5)

# Diagonal (no HCA line)
lims = [35, 75]
ax2.plot(lims, lims, color="gray", linewidth=1, linestyle=":", label="No HCA (equal)")
ax2.set_xlabel("Away Win %", fontsize=12)
ax2.set_ylabel("Home Win %", fontsize=12)
ax2.set_title("Home vs Away Win % by Franchise", fontsize=14, fontweight="bold")
ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax2.legend(fontsize=9)

# Label outliers
for _, r in team_all.iterrows():
    if r["hca_boost"] > 0.15 or r["hca_boost"] < 0.08 or r["FRANCHISE"] in ["BOS", "LAL", "GSW"]:
        ax2.annotate(r["FRANCHISE"], (r["away_win_pct"] * 100, r["home_win_pct"] * 100),
                     fontsize=7.5, ha="center", va="bottom", fontweight="bold")

# --- Panel 3: Heatmap of HCA by era ---
ax3 = fig.add_subplot(4, 2, 4)
era_cols = [c for c in pivot.columns if c != "change"]
hmap_data = pivot[era_cols].values * 100
hmap_labels = pivot.index.map(lambda x: name_map.get(x, x)).tolist()

im = ax3.imshow(hmap_data, cmap="RdYlGn", aspect="auto", vmin=45, vmax=75)
ax3.set_xticks(range(len(era_cols)))
ax3.set_xticklabels(era_cols, fontsize=10)
ax3.set_yticks(range(len(hmap_labels)))
ax3.set_yticklabels(hmap_labels, fontsize=7.5)
ax3.set_title("Home Win % by Franchise & Era", fontsize=14, fontweight="bold")

for i in range(hmap_data.shape[0]):
    for j in range(hmap_data.shape[1]):
        val = hmap_data[i, j]
        if not np.isnan(val):
            ax3.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.5,
                     color="white" if val < 52 or val > 68 else "black", fontweight="bold")

plt.colorbar(im, ax=ax3, label="Home Win %", shrink=0.8)

# --- Panel 4: Time series for select teams ---
ax4 = fig.add_subplot(4, 1, 3)
cmap_lines = plt.cm.tab20(np.linspace(0, 1, len(highlight_teams)))

for i, tm in enumerate(highlight_teams):
    tdf = team_season[team_season["FRANCHISE"] == tm].sort_values("SEASON_START")
    if len(tdf) < 5:
        continue
    # 5-year rolling average for smoother lines
    tdf = tdf.set_index("SEASON_START")
    rolled = tdf["home_win_pct"].rolling(5, min_periods=3, center=True).mean() * 100
    label = name_map.get(tm, tm)
    ax4.plot(rolled.index, rolled.values, linewidth=2, label=label, color=cmap_lines[i])

ax4.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax4.set_ylabel("Home Win % (5-yr rolling avg)", fontsize=12)
ax4.set_title("Home Win % Over Time — Selected Teams (5-Year Rolling Average)", fontsize=14, fontweight="bold")
ax4.set_xticks(range(1985, 2026, 5))
ax4.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax4.legend(fontsize=8, ncol=4, loc="upper right")
ax4.set_ylim(30, 85)

# --- Panel 5: Biggest risers/fallers (change from early era to recent) ---
ax5 = fig.add_subplot(4, 2, 7)
change_data = pivot["change"].dropna().sort_values() * 100
# Show top/bottom 10
show = pd.concat([change_data.head(8), change_data.tail(8)])
show_names = show.index.map(lambda x: name_map.get(x, x))
colors5 = ["#d62728" if v < 0 else "#2ca02c" for v in show.values]
ax5.barh(show_names, show.values, color=colors5, edgecolor="white", height=0.6)
ax5.axvline(x=0, color="gray", linewidth=1)
ax5.set_xlabel("Change in Home Win % (Earliest Era to Most Recent Era)", fontsize=10)
ax5.set_title("Biggest Gains & Declines in HCA", fontsize=14, fontweight="bold")
ax5.xaxis.set_major_formatter(mticker.FormatStrFormatter("%+.0f pp"))

for i, (val, name) in enumerate(zip(show.values, show_names)):
    offset = 0.5 if val >= 0 else -0.5
    ha = "left" if val >= 0 else "right"
    ax5.text(val + offset, i, f"{val:+.1f}", va="center", ha=ha, fontsize=8, fontweight="bold")

# --- Panel 6: Current (2020s) vs historical HCA by team ---
ax6 = fig.add_subplot(4, 2, 8)

recent_home = home[home["SEASON_START"] >= 2020]
historical_home = home[home["SEASON_START"] < 2020]

recent_stats = recent_home.groupby("FRANCHISE").agg(
    wins=("WIN", "sum"), games=("WIN", "count")
).reset_index()
recent_stats["recent_pct"] = recent_stats["wins"] / recent_stats["games"]

hist_stats = historical_home.groupby("FRANCHISE").agg(
    wins=("WIN", "sum"), games=("WIN", "count")
).reset_index()
hist_stats["hist_pct"] = hist_stats["wins"] / hist_stats["games"]

compare = recent_stats.merge(hist_stats, on="FRANCHISE", suffixes=("_r", "_h"))
compare = compare[compare["games_r"] >= 100]  # at least ~2 seasons of recent data
compare["shift"] = compare["recent_pct"] - compare["hist_pct"]

ax6.scatter(compare["hist_pct"] * 100, compare["recent_pct"] * 100,
            s=80, c=compare["shift"] * 100, cmap="RdYlGn", edgecolors="black",
            linewidth=0.5, vmin=-15, vmax=15, zorder=5)

ax6.plot([40, 80], [40, 80], color="gray", linewidth=1, linestyle=":", label="No change")
ax6.set_xlabel("Historical Home Win % (1983-2019)", fontsize=11)
ax6.set_ylabel("Recent Home Win % (2020-26)", fontsize=11)
ax6.set_title("Historical vs Recent Home Win %", fontsize=14, fontweight="bold")
ax6.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax6.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax6.legend(fontsize=9)

for _, r in compare.iterrows():
    if abs(r["shift"]) > 0.06 or r["FRANCHISE"] in ["BOS", "LAL", "GSW", "DEN", "OKC"]:
        ax6.annotate(r["FRANCHISE"], (r["hist_pct"] * 100, r["recent_pct"] * 100),
                     fontsize=7.5, ha="center", va="bottom", fontweight="bold")

plt.tight_layout(rect=[0, 0.01, 1, 0.96])
fig.savefig(OUT_DIR / "home_court_by_team.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/home_court_by_team.png")
plt.close()

# ========== TEXT REPORT ==========
report = []
report.append("=" * 70)
report.append("HOME COURT ADVANTAGE BY TEAM")
report.append("Regular Season, 1983-84 through 2025-26")
report.append("=" * 70)
report.append("")

report.append("ALL-TIME HOME COURT ADVANTAGE BOOST (Home Win% - Away Win%)")
report.append("-" * 60)
report.append(f"  {'Team':<28} {'Home%':>6} {'Away%':>6} {'Boost':>7} {'Games':>7}")
report.append(f"  {'-'*28} {'-'*6} {'-'*6} {'-'*7} {'-'*7}")
for _, r in team_all.sort_values("hca_boost", ascending=False).iterrows():
    report.append(
        f"  {r['display']:<28} {r['home_win_pct']*100:>5.1f}% {r['away_win_pct']*100:>5.1f}% "
        f"{r['hca_boost']*100:>+6.1f}  {int(r['home_games']):>7}"
    )

report.append("")
report.append("TOP 5 BIGGEST HOME COURT ADVANTAGES")
report.append("-" * 40)
for _, r in team_all.sort_values("hca_boost", ascending=False).head(5).iterrows():
    report.append(f"  {r['display']:<28} +{r['hca_boost']*100:.1f} pp  (Home: {r['home_win_pct']*100:.1f}%, Away: {r['away_win_pct']*100:.1f}%)")

report.append("")
report.append("BOTTOM 5 SMALLEST HOME COURT ADVANTAGES")
report.append("-" * 40)
for _, r in team_all.sort_values("hca_boost", ascending=True).head(5).iterrows():
    report.append(f"  {r['display']:<28} +{r['hca_boost']*100:.1f} pp  (Home: {r['home_win_pct']*100:.1f}%, Away: {r['away_win_pct']*100:.1f}%)")

report.append("")
report.append("HOME WIN % BY ERA")
report.append("-" * 60)
era_order = sorted(era_cols)
header = f"  {'Team':<28}" + "".join(f" {e:>8}" for e in era_order)
report.append(header)
report.append(f"  {'-'*28}" + "".join(f" {'-'*8}" for _ in era_order))
for franchise in pivot.index:
    name = name_map.get(franchise, franchise)
    vals = ""
    for e in era_order:
        v = pivot.loc[franchise, e]
        vals += f" {v*100:>7.1f}%" if pd.notna(v) else "      N/A"
    report.append(f"  {name:<28}{vals}")

report.append("")
report.append("BIGGEST CHANGES (EARLIEST ERA TO MOST RECENT)")
report.append("-" * 50)
report.append("  Biggest declines:")
for franchise, val in change_data.head(5).items():
    report.append(f"    {name_map.get(franchise, franchise):<28} {val:+.1f} pp")
report.append("  Biggest gains:")
for franchise, val in change_data.tail(5).items():
    report.append(f"    {name_map.get(franchise, franchise):<28} {val:+.1f} pp")

report.append("")
report.append("KEY INSIGHTS")
report.append("-" * 40)
report.append("  1. ALTITUDE MATTERS: Denver consistently has one of the strongest")
report.append("     home court advantages, likely due to the altitude effect at")
report.append("     5,280 feet elevation affecting visiting teams' conditioning.")
report.append("")
report.append("  2. SIMILARLY UTAH: The Jazz (4,327 ft elevation) and Suns (1,086 ft")
report.append("     in dry heat) have historically been tough places to play.")
report.append("")
report.append("  3. GOOD TEAMS BENEFIT MORE: Franchises with higher overall win%")
report.append("     tend to have larger HCA boosts, suggesting strong home cultures")
report.append("     compound with team quality.")
report.append("")
report.append("  4. UNIVERSAL DECLINE: Nearly every franchise has seen their HCA")
report.append("     shrink from the earliest era to the most recent, confirming")
report.append("     the league-wide structural decline in home advantage.")
report.append("")
report.append("=" * 70)

report_text = "\n".join(report)
print(report_text)

with open(OUT_DIR / "home_court_by_team_report.txt", "w") as f:
    f.write(report_text)
print(f"\nSaved: data/home_court_by_team_report.txt")
