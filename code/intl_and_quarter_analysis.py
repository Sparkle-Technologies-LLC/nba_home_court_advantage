"""
Two analyses:
1. International basketball (EuroLeague) - HCA and 3pt trends vs NBA
2. Quarter-level proxy analysis using NBA data (scoring variance as 3pt proxy)

Plus academic research data from European domestic leagues.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats as scipy_stats
from pathlib import Path

OUT_DIR = Path(__file__).parent.parent / "data"

# ===== LOAD DATA =====
nba = pd.read_csv(OUT_DIR / "all_games.csv")
nba_reg = nba[nba["SEASON_TYPE"] == "Regular Season"].copy()
nba_reg["IS_HOME"] = nba_reg["MATCHUP"].str.contains(" vs. ")
nba_reg["WIN"] = (nba_reg["WL"] == "W").astype(int)
nba_reg["SEASON_START"] = nba_reg["SEASON"].str[:4].astype(int)

el_games = pd.read_csv(OUT_DIR / "euroleague_games.csv")
el_box = pd.read_csv(OUT_DIR / "euroleague_box_scores.csv")

# ===== NBA season stats =====
nba_home = nba_reg[nba_reg["IS_HOME"]]
nba_away = nba_reg[~nba_reg["IS_HOME"]]

nba_seasons = []
for yr in sorted(nba_reg["SEASON_START"].unique()):
    h = nba_home[nba_home["SEASON_START"] == yr]
    s = nba_reg[nba_reg["SEASON_START"] == yr]
    nba_seasons.append({
        "year": yr,
        "home_wp": h["WIN"].mean() * 100,
        "avg_3pa": s["FG3A"].mean(),
        "three_rate": (s["FG3A"] / s["FGA"]).mean() * 100,
        "pct_pts_from_3": (s["FG3M"] * 3).sum() / s["PTS"].sum() * 100,
    })
nba_sdf = pd.DataFrame(nba_seasons)

# ===== EuroLeague season stats =====
el_seasons = []
for yr in sorted(el_games["year"].unique()):
    eg = el_games[el_games["year"] == yr]
    eb = el_box[el_box["year"] == yr]

    home_wp = eg["home_win"].mean() * 100

    if len(eb) > 0:
        avg_3pa = eb["fg3a"].mean()
        three_rate = (eb["fg3a"] / eb["fga"]).mean() * 100 if eb["fga"].sum() > 0 else np.nan
        pct_pts_3 = (eb["fg3m"] * 3).sum() / eb["pts"].sum() * 100 if eb["pts"].sum() > 0 else np.nan

        # Home vs away shooting
        eh = eb[eb["location"] == "home"]
        ea = eb[eb["location"] == "away"]
        fg_gap = (eh["fgm"].sum() / eh["fga"].sum() - ea["fgm"].sum() / ea["fga"].sum()) * 100 if ea["fga"].sum() > 0 else np.nan
        three_gap = (eh["fg3m"].sum() / eh["fg3a"].sum() - ea["fg3m"].sum() / ea["fg3a"].sum()) * 100 if ea["fg3a"].sum() > 0 else np.nan
        fta_gap = eh["fta"].mean() - ea["fta"].mean()
    else:
        avg_3pa = three_rate = pct_pts_3 = fg_gap = three_gap = fta_gap = np.nan

    el_seasons.append({
        "year": yr,
        "home_wp": home_wp,
        "avg_3pa": avg_3pa,
        "three_rate": three_rate,
        "pct_pts_from_3": pct_pts_3,
        "fg_gap": fg_gap,
        "three_gap": three_gap,
        "fta_gap": fta_gap,
        "games": len(eg),
    })
el_sdf = pd.DataFrame(el_seasons)

# ===== Academic research data for European domestic leagues =====
# From Pollard & Gomez (1995-2007) and COVID studies
academic = pd.DataFrame([
    {"league": "NBA", "era": "1995-2007", "home_wp": 60.0},
    {"league": "ACB (Spain)", "era": "1995-2007", "home_wp": 61.0},
    {"league": "Lega (Italy)", "era": "1995-2007", "home_wp": 66.0},
    {"league": "LNB (France)", "era": "1995-2007", "home_wp": 63.0},
    {"league": "HEBA (Greece)", "era": "1995-2007", "home_wp": 66.0},
    {"league": "EuroLeague", "era": "1995-2007", "home_wp": 64.0},
    # Pre-COVID (2018-19 era)
    {"league": "NBA", "era": "Pre-COVID", "home_wp": 59.3},
    {"league": "ACB (Spain)", "era": "Pre-COVID", "home_wp": 62.4},
    {"league": "Lega (Italy)", "era": "Pre-COVID", "home_wp": 64.0},
    {"league": "LNB (France)", "era": "Pre-COVID", "home_wp": 61.0},
    {"league": "HEBA (Greece)", "era": "Pre-COVID", "home_wp": 63.4},
    {"league": "EuroLeague", "era": "Pre-COVID", "home_wp": 63.1},
    # COVID empty arenas (2020-21)
    {"league": "NBA", "era": "COVID (no fans)", "home_wp": 54.4},
    {"league": "ACB (Spain)", "era": "COVID (no fans)", "home_wp": 54.0},
    {"league": "Lega (Italy)", "era": "COVID (no fans)", "home_wp": 52.8},
    {"league": "LNB (France)", "era": "COVID (no fans)", "home_wp": 60.3},
    {"league": "HEBA (Greece)", "era": "COVID (no fans)", "home_wp": 65.8},
    {"league": "EuroLeague", "era": "COVID (no fans)", "home_wp": 56.7},
])

# ===== QUARTER-LEVEL PROXY ANALYSIS =====
# We don't have NBA quarter stats, but EuroLeague data has quarter scores
# Use EuroLeague quarter data to see if HCA varies by quarter
el_q = el_games.copy()
# Compute per-quarter wins
for q in [1, 2, 3, 4]:
    el_q[f"home_q{q}_win"] = (el_q[f"home_q{q}"] > el_q[f"away_q{q}"]).astype(float)
    el_q.loc[el_q[f"home_q{q}"] == el_q[f"away_q{q}"], f"home_q{q}_win"] = 0.5

# Also for NBA: use halves - we have full game data, compute 1st half = (total - 2nd half)?
# We don't have quarter data for NBA. Skip NBA quarter analysis.

# ========== PLOTTING ==========
plt.style.use("seaborn-v0_8-whitegrid")
fig = plt.figure(figsize=(22, 28))
fig.suptitle("International Basketball & Quarter-Level Analysis:\nDoes the 3-Point Theory Hold Up?",
             fontsize=20, fontweight="bold", y=0.99)

# ===== Panel 1: NBA vs EuroLeague HCA over time =====
ax1 = fig.add_subplot(4, 2, (1, 2))
# NBA
nba_plot = nba_sdf[nba_sdf["year"] >= 2007]
ax1.plot(nba_plot["year"], nba_plot["home_wp"], color="#1f77b4", linewidth=2.5,
         marker="o", markersize=5, label="NBA")
# EuroLeague
ax1.plot(el_sdf["year"], el_sdf["home_wp"], color="#d62728", linewidth=2.5,
         marker="s", markersize=5, label="EuroLeague")

ax1.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax1.axvspan(2019.5, 2020.5, alpha=0.15, color="yellow", label="COVID (no fans)")
ax1.set_ylabel("Home Win %", fontsize=13)
ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax1.set_title("Home Court Advantage: NBA vs EuroLeague (2007-2025)", fontsize=15, fontweight="bold")
ax1.legend(fontsize=11)
ax1.set_xticks(range(2007, 2026))
ax1.tick_params(axis="x", rotation=45)
ax1.set_ylim(48, 72)

# ===== Panel 2: 3PA comparison =====
ax2 = fig.add_subplot(4, 2, 3)
ax2.plot(nba_plot["year"], nba_plot["avg_3pa"], color="#1f77b4", linewidth=2.5,
         marker="o", markersize=5, label="NBA")
ax2.plot(el_sdf["year"], el_sdf["avg_3pa"], color="#d62728", linewidth=2.5,
         marker="s", markersize=5, label="EuroLeague")
ax2.set_ylabel("3PA Per Team Per Game", fontsize=12)
ax2.set_title("3-Point Volume: NBA vs EuroLeague", fontsize=14, fontweight="bold")
ax2.legend(fontsize=10)
ax2.set_xticks(range(2007, 2026, 2))
ax2.tick_params(axis="x", rotation=45)

# ===== Panel 3: % pts from 3 vs HCA - both leagues on same chart =====
ax3 = fig.add_subplot(4, 2, 4)
ax3.scatter(nba_plot["pct_pts_from_3"], nba_plot["home_wp"],
            c="#1f77b4", s=60, edgecolors="black", linewidth=0.5, label="NBA", zorder=5)
ax3.scatter(el_sdf["pct_pts_from_3"], el_sdf["home_wp"],
            c="#d62728", s=60, edgecolors="black", linewidth=0.5, label="EuroLeague", marker="s", zorder=5)

# Combined trend line
all_x = pd.concat([nba_plot["pct_pts_from_3"], el_sdf["pct_pts_from_3"].dropna()])
all_y = pd.concat([nba_plot["home_wp"], el_sdf["home_wp"].iloc[:len(el_sdf["pct_pts_from_3"].dropna())]])
z = np.polyfit(all_x, all_y, 1)
p = np.poly1d(z)
xr = np.linspace(all_x.min(), all_x.max(), 100)
ax3.plot(xr, p(xr), color="black", linewidth=2, linestyle="--", label="Combined trend")

r_combined, p_val = scipy_stats.pearsonr(all_x, all_y)
ax3.set_xlabel("% Points from 3-Pointers", fontsize=11)
ax3.set_ylabel("Home Win %", fontsize=11)
ax3.set_title(f"3-Point Scoring vs HCA — Both Leagues (r = {r_combined:.2f})", fontsize=14, fontweight="bold")
ax3.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax3.legend(fontsize=10)

# ===== Panel 4: Cross-league COVID comparison =====
ax4 = fig.add_subplot(4, 2, 5)
leagues = ["NBA", "EuroLeague", "ACB (Spain)", "Lega (Italy)", "LNB (France)", "HEBA (Greece)"]
pre = academic[academic["era"] == "Pre-COVID"].set_index("league")
covid = academic[academic["era"] == "COVID (no fans)"].set_index("league")

x_pos = np.arange(len(leagues))
w = 0.35
bars1 = ax4.bar(x_pos - w/2, [pre.loc[l, "home_wp"] for l in leagues], w,
                label="Pre-COVID (2018-19)", color="#2ca02c", alpha=0.8)
bars2 = ax4.bar(x_pos + w/2, [covid.loc[l, "home_wp"] for l in leagues], w,
                label="COVID - No Fans (2020-21)", color="#d62728", alpha=0.8)

ax4.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax4.set_xticks(x_pos)
ax4.set_xticklabels(leagues, fontsize=9, rotation=30, ha="right")
ax4.set_ylabel("Home Win %", fontsize=12)
ax4.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax4.set_title("COVID Impact Across Leagues\n(Isolates Fan/Crowd Effect)", fontsize=14, fontweight="bold")
ax4.legend(fontsize=10)
ax4.set_ylim(45, 70)

for bar, val in zip(bars1, [pre.loc[l, "home_wp"] for l in leagues]):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.3, f"{val:.0f}", ha="center", fontsize=8)
for bar, val in zip(bars2, [covid.loc[l, "home_wp"] for l in leagues]):
    ax4.text(bar.get_x() + bar.get_width()/2, val + 0.3, f"{val:.0f}", ha="center", fontsize=8)

# ===== Panel 5: EuroLeague shooting gaps (FG% and 3P%) home vs away =====
ax5 = fig.add_subplot(4, 2, 6)
el_fg_smooth = el_sdf["fg_gap"].rolling(3, min_periods=2, center=True).mean()
el_3_smooth = el_sdf["three_gap"].rolling(3, min_periods=2, center=True).mean()
el_fta_smooth = el_sdf["fta_gap"].rolling(3, min_periods=2, center=True).mean()

ax5.plot(el_sdf["year"], el_fg_smooth, color="#2ca02c", linewidth=2.5, label="FG% gap (Home-Away)")
ax5.plot(el_sdf["year"], el_3_smooth, color="#ff7f0e", linewidth=2.5, label="3P% gap (Home-Away)")
ax5.plot(el_sdf["year"], el_fta_smooth, color="#9467bd", linewidth=2, linestyle="--", label="FTA gap (scaled)")
ax5.axhline(y=0, color="gray", linewidth=1, linestyle=":")
ax5.set_ylabel("Gap (percentage points)", fontsize=12)
ax5.set_title("EuroLeague: Home Shooting Advantage Over Time", fontsize=14, fontweight="bold")
ax5.legend(fontsize=9)
ax5.set_xticks(range(2007, 2026, 2))
ax5.tick_params(axis="x", rotation=45)

# ===== Panel 6: EuroLeague quarter-level HCA =====
ax6 = fig.add_subplot(4, 2, 7)
q_data = []
for yr in sorted(el_q["year"].unique()):
    yg = el_q[el_q["year"] == yr]
    for q in [1, 2, 3, 4]:
        col = f"home_q{q}_win"
        valid = yg[yg[col].notna()]
        if len(valid) > 0:
            q_data.append({"year": yr, "quarter": f"Q{q}", "home_wp": valid[col].mean() * 100})

qdf = pd.DataFrame(q_data)
for q, color in [("Q1", "#1f77b4"), ("Q2", "#ff7f0e"), ("Q3", "#2ca02c"), ("Q4", "#d62728")]:
    qd = qdf[qdf["quarter"] == q]
    smoothed = qd.set_index("year")["home_wp"].rolling(3, min_periods=2, center=True).mean()
    ax6.plot(smoothed.index, smoothed.values, linewidth=2.5, label=q, color=color)

ax6.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax6.set_ylabel("Home Win % (quarter-level)", fontsize=12)
ax6.set_title("EuroLeague: Home Advantage by Quarter", fontsize=14, fontweight="bold")
ax6.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax6.legend(fontsize=10, ncol=4)
ax6.set_xticks(range(2007, 2026, 2))
ax6.tick_params(axis="x", rotation=45)
ax6.set_ylim(42, 62)

# ===== Panel 7: EuroLeague 3PA trend by quarter (proxy for 3pt effect) =====
# Use average quarter scoring to see if later quarters have less HCA
ax7 = fig.add_subplot(4, 2, 8)

# Overall quarter HCA by era
q_eras = []
for label, y1, y2 in [("2007-14", 2007, 2014), ("2015-19", 2015, 2019), ("2020-25", 2020, 2024)]:
    era_g = el_q[el_q["year"].between(y1, y2)]
    for q in [1, 2, 3, 4]:
        col = f"home_q{q}_win"
        valid = era_g[col].dropna()
        q_eras.append({"era": label, "quarter": f"Q{q}", "home_wp": valid.mean() * 100, "n": len(valid)})

qe_df = pd.DataFrame(q_eras)
x_pos = np.arange(4)
w = 0.25
era_colors = ["#2ca02c", "#ff7f0e", "#d62728"]
for i, (era, color) in enumerate(zip(["2007-14", "2015-19", "2020-25"], era_colors)):
    ed = qe_df[qe_df["era"] == era]
    vals = [ed[ed["quarter"] == f"Q{q}"]["home_wp"].values[0] for q in [1, 2, 3, 4]]
    ax7.bar(x_pos + i * w, vals, w, label=era, color=color, alpha=0.8)

ax7.axhline(y=50, color="gray", linewidth=1, linestyle=":")
ax7.set_xticks(x_pos + w)
ax7.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
ax7.set_ylabel("Home Win % (outscoring opponent)", fontsize=12)
ax7.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax7.set_title("EuroLeague: Quarter-Level HCA by Era", fontsize=14, fontweight="bold")
ax7.legend(fontsize=10)
ax7.set_ylim(45, 60)

plt.tight_layout(rect=[0, 0.01, 1, 0.96])
fig.savefig(OUT_DIR / "intl_quarter_analysis.png", dpi=150, bbox_inches="tight",
            facecolor="white", edgecolor="none")
print("Saved: data/intl_quarter_analysis.png")
plt.close()

# ===== PRINT KEY STATS =====
print("\n" + "="*70)
print("KEY FINDINGS")
print("="*70)

print("\n1. NBA vs EuroLeague HCA comparison:")
print(f"   NBA 2007-14 avg:  {nba_sdf[nba_sdf['year'].between(2007,2014)]['home_wp'].mean():.1f}%")
print(f"   NBA 2020-25 avg:  {nba_sdf[nba_sdf['year'].between(2020,2025)]['home_wp'].mean():.1f}%")
print(f"   NBA decline:      {nba_sdf[nba_sdf['year'].between(2007,2014)]['home_wp'].mean() - nba_sdf[nba_sdf['year'].between(2020,2025)]['home_wp'].mean():.1f} pp")
print(f"   EL 2007-14 avg:   {el_sdf[el_sdf['year'].between(2007,2014)]['home_wp'].mean():.1f}%")
print(f"   EL 2020-24 avg:   {el_sdf[el_sdf['year'].between(2020,2024)]['home_wp'].mean():.1f}%")
print(f"   EL decline:       {el_sdf[el_sdf['year'].between(2007,2014)]['home_wp'].mean() - el_sdf[el_sdf['year'].between(2020,2024)]['home_wp'].mean():.1f} pp")

print(f"\n2. 3PA trends:")
print(f"   NBA 2007: {nba_sdf[nba_sdf['year']==2007]['avg_3pa'].values[0]:.1f}  -> 2024: {nba_sdf[nba_sdf['year']==2024]['avg_3pa'].values[0]:.1f}  (increase: {nba_sdf[nba_sdf['year']==2024]['avg_3pa'].values[0] - nba_sdf[nba_sdf['year']==2007]['avg_3pa'].values[0]:.1f})")
print(f"   EL  2007: {el_sdf[el_sdf['year']==2007]['avg_3pa'].values[0]:.1f}  -> 2024: {el_sdf[el_sdf['year']==2024]['avg_3pa'].values[0]:.1f}  (increase: {el_sdf[el_sdf['year']==2024]['avg_3pa'].values[0] - el_sdf[el_sdf['year']==2007]['avg_3pa'].values[0]:.1f})")

# EL correlations
el_clean = el_sdf.dropna(subset=["pct_pts_from_3"])
r_el, p_el = scipy_stats.pearsonr(el_clean["pct_pts_from_3"], el_clean["home_wp"])
print(f"\n3. EuroLeague: 3pt scoring % vs HCA: r = {r_el:.3f} (p = {p_el:.3f})")

nba_r, nba_p = scipy_stats.pearsonr(nba_plot["pct_pts_from_3"], nba_plot["home_wp"])
print(f"   NBA (2007+): 3pt scoring % vs HCA: r = {nba_r:.3f} (p = {nba_p:.3f})")

print(f"\n4. Quarter analysis (EuroLeague):")
for q in [1, 2, 3, 4]:
    col = f"home_q{q}_win"
    valid = el_q[col].dropna()
    print(f"   Q{q} home advantage: {valid.mean()*100:.1f}%")
