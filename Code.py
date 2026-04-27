# SSL + ENV SETUP 
# Disables SSL verification (needed in some environments for NLTK downloads)
import ssl
import os
ssl._create_default_https_context = ssl._create_unverified_context

# ── LIBRARIES ────────────────────────────────────────────────────────────────
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import matplotlib.lines as mlines
from scipy import stats
import seaborn as sns

# NLTK libraries for text analysis of summary output
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter

warnings.filterwarnings("ignore")

# Download required NLTK data
for pkg in ["punkt", "punkt_tab", "stopwords", "vader_lexicon"]:
    nltk.download(pkg, quiet=True)

# ── 0. FILE PATHS ──────────────────────────────────────────────────────────────
# Uses script location to build relative paths (portable across machines)
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csv files")

FILES = {
    "national":  os.path.join(DATA_DIR, "DiabetesAtlas_NationalData.csv"),
    "age":       os.path.join(DATA_DIR, "DiabetesAtlas_NationalDataAge.csv"),
    "education": os.path.join(DATA_DIR, "DiabetesAtlas_LineChartDataEducation.csv"),
    "sex":       os.path.join(DATA_DIR, "DiabetesAtlas_LineChartDataSex.csv"),
}

# ── 1. HELPERS ─────────────────────────────────────────────────────────────────
COLORS = {
    "red":    "#E24B4A",
    "blue":   "#378ADD",
    "green":  "#639922",
    "amber":  "#BA7517",
    "teal":   "#1D9E75",
    "purple": "#7F77DD",
    "gray":   "#888780",
    "pink":   "#D4537E",
}

def load_cdc_csv(path):
    """Read a CDC-formatted CSV (2-row header, trailing attribution row)."""
    df = pd.read_csv(path, skiprows=2)
    
     # Drop non-data rows (CDC files often have footnotes at bottom)
    df = df[pd.to_numeric(df.iloc[:, 0], errors="coerce").notna()].copy()
    
     # Clean column names
    df.columns = [c.strip().rstrip(",") for c in df.columns]
    
      # Remove unnamed junk columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    
    df["Year"] = df["Year"].astype(int)
    return df

def style_ax(ax, title="", xlabel="", ylabel="", pct_fmt=True):
    """
    Standardizes plot appearance across all figures
    """
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    if pct_fmt:
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    return ax

def add_ci(ax, df, year_col, lo_col, hi_col, color):
    """
    Adds confidence interval shading to a plot
    """
    ax.fill_between(df[year_col], df[lo_col], df[hi_col], alpha=0.15, color=color)


# ── 2. LOAD DATA ───────────────────────────────────────────────────────────────
nat = load_cdc_csv(FILES["national"])
age = load_cdc_csv(FILES["age"])
edu = load_cdc_csv(FILES["education"])
sex = load_cdc_csv(FILES["sex"])

print("Datasets loaded successfully.\n")


# ── 3. Q1 – NATIONAL TREND OVER TIME ──────────────────────────────────────────
# Extract core variables
years = nat["Year"].values
total = nat["Total - Percentage"].values

# Linear regression for long-term trend
slope, intercept, r, p, _ = stats.linregress(years, total)

# Short-term trend (last 6 years)
recent_slope = stats.linregress(years[-6:], total[-6:])[0]

# Identify peak prevalence year
peak_idx = np.argmax(total)

fig1, axes1 = plt.subplots(2, 1, figsize=(12, 9))
fig1.suptitle("Q1 – Are rates climbing, or are we finally doing something right?",
              fontsize=14, fontweight="bold")

# Top: rate + CI + trend line
ax = axes1[0]
add_ci(ax, nat, "Year", "Total - 95% Lower Limit", "Total - 95% Upper Limit", COLORS["red"])
ax.plot(years, total, color=COLORS["red"], lw=2.5, marker="o", ms=4, label="National rate")
ax.plot(years, intercept + slope * years, "--", color=COLORS["gray"], lw=1.5,
        label=f"Overall trend: {slope:+.3f}%/yr  (R²={r**2:.2f})")
ax.annotate(f"Peak: {total[peak_idx]:.1f}% ({years[peak_idx]})",
            xy=(years[peak_idx], total[peak_idx]),
            xytext=(years[peak_idx] - 7, total[peak_idx] + 0.35),
            arrowprops=dict(arrowstyle="->", color=COLORS["red"]), fontsize=9)
ax.annotate(f"Latest: {total[-1]:.1f}% ({years[-1]})",
            xy=(years[-1], total[-1]),
            xytext=(years[-1] - 8, total[-1] + 0.35),
            arrowprops=dict(arrowstyle="->", color=COLORS["blue"]), fontsize=9)
style_ax(ax, "National age-adjusted diabetes rate (2000–2024)", "", "Prevalence (%)")
ax.legend(fontsize=9)

# Bottom: year-over-year change
ax2 = axes1[1]
yoy = np.diff(total)
bar_colors = [COLORS["red"] if v > 0 else COLORS["teal"] for v in yoy]
ax2.bar(years[1:], yoy, color=bar_colors, width=0.7)
ax2.axhline(0, color="black", lw=0.8)
style_ax(ax2, "Year-over-year change in national rate", "Year", "Change (pp)", pct_fmt=False)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.2f%%"))
ax2.legend(handles=[
    Patch(color=COLORS["red"],  label="Rate increased"),
    Patch(color=COLORS["teal"], label="Rate decreased"),
], fontsize=9)

plt.tight_layout()
plt.savefig("fig1_national_trend.png", dpi=150, bbox_inches="tight")
print("Saved fig1_national_trend.png")

print(f"\nQ1 Summary:")
print(f"  2000 rate       : {total[0]:.1f}%")
print(f"  2024 rate       : {total[-1]:.1f}%")
print(f"  Peak            : {total[peak_idx]:.1f}% in {years[peak_idx]}")
print(f"  Overall slope   : {slope:+.4f}%/yr")
print(f"  2019-2024 slope : {recent_slope:+.4f}%/yr  "
      f"({'still rising' if recent_slope > 0 else 'levelling off / declining'})")


# ── 4. Q2 – EDUCATION LEVEL ───────────────────────────────────────────────────
edu_series = {
    "< High school": (COLORS["red"],   "< High School - Percentage", "< High School - Lower Limit", "< High School - Upper Limit"),
    "High school":   (COLORS["amber"], "High School - Percentage",   "High School - Lower Limit",   "High School - Upper Limit"),
    "> High school": (COLORS["teal"],  "> High School - Percentage", "> High School - Lower Limit", "> High School - Upper Limit"),
}

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle("Q2 – How do rates differ by education level?",
              fontsize=14, fontweight="bold")

ax = axes2[0]
for label, (color, pct, lo_c, hi_c) in edu_series.items():
    add_ci(ax, edu, "Year", lo_c, hi_c, color)
    ax.plot(edu["Year"], edu[pct], lw=2, color=color, label=label, marker="o", ms=3)
style_ax(ax, "Diabetes rate by education level (2000–2024)", "Year", "Age-adjusted %")
ax.legend(fontsize=9)

ax2 = axes2[1]
gap = edu["< High School - Percentage"].values - edu["> High School - Percentage"].values
ax2.fill_between(edu["Year"], 0, gap, alpha=0.25, color=COLORS["red"])
ax2.plot(edu["Year"], gap, color=COLORS["red"], lw=2, marker="o", ms=3, label="Education gap")
ax2.axhline(gap.mean(), color=COLORS["gray"], ls="--", lw=1.2,
            label=f"Mean gap: {gap.mean():.1f} pp")
style_ax(ax2, "Gap: < High school minus > High school", "Year", "Percentage point gap", pct_fmt=False)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f pp"))
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("fig2_education.png", dpi=150, bbox_inches="tight")
print("Saved fig2_education.png")

print(f"\nQ2 Summary (latest year {edu['Year'].iloc[-1]}):")
for lbl, (_, pct, _, _) in edu_series.items():
    print(f"  {lbl:<20} {edu[pct].iloc[-1]:.1f}%")
print(f"  Education gap (< HS vs > HS): {gap[-1]:.1f} pp  (was {gap[0]:.1f} pp in 2000)")


# ── 5. Q3 – SEX ───────────────────────────────────────────────────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 6))
fig3.suptitle("Q3 – How do rates differ by sex?", fontsize=14, fontweight="bold")

ax = axes3[0]
add_ci(ax, sex, "Year", "Male - Lower Limit",   "Male - Upper Limit",   COLORS["blue"])
add_ci(ax, sex, "Year", "Female - Lower Limit", "Female - Upper Limit", COLORS["pink"])
ax.plot(sex["Year"], sex["Male - Percentage"],   lw=2, color=COLORS["blue"], label="Male",   marker="o", ms=3)
ax.plot(sex["Year"], sex["Female - Percentage"], lw=2, color=COLORS["pink"], label="Female", marker="s", ms=3)
style_ax(ax, "Diabetes rate by sex (2000–2024)", "Year", "Age-adjusted %")
ax.legend(fontsize=9)

ax2 = axes3[1]
sex_gap = sex["Male - Percentage"].values - sex["Female - Percentage"].values
bar_colors_sex = [COLORS["blue"] if v > 0 else COLORS["pink"] for v in sex_gap]
ax2.bar(sex["Year"], sex_gap, color=bar_colors_sex, width=0.7, alpha=0.85)
ax2.axhline(0, color="black", lw=0.8)
ax2.axhline(sex_gap.mean(), color=COLORS["gray"], ls="--", lw=1.2)
style_ax(ax2, "Male minus female rate each year", "Year", "Percentage point difference", pct_fmt=False)
ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%+.1f pp"))
ax2.legend(handles=[
    Patch(color=COLORS["blue"], label="Males higher"),
    Patch(color=COLORS["pink"], label="Females higher"),
    mlines.Line2D([], [], color=COLORS["gray"], ls="--", label=f"Mean gap {sex_gap.mean():.2f} pp"),
], fontsize=9)

plt.tight_layout()
plt.savefig("fig3_sex.png", dpi=150, bbox_inches="tight")
print("Saved fig3_sex.png")

print(f"\nQ3 Summary (latest year {sex['Year'].iloc[-1]}):")
print(f"  Male   : {sex['Male - Percentage'].iloc[-1]:.1f}%")
print(f"  Female : {sex['Female - Percentage'].iloc[-1]:.1f}%")
print(f"  Gap    : {sex_gap[-1]:+.1f} pp  (positive = males higher)")


# ── 6. Q4 – AGE GROUPS ────────────────────────────────────────────────────────
age_series = {
    "18-44": (COLORS["teal"],   "18-44 - Percentage", "18-44 - 95% Lower Limit", "18-44 - 95% Upper Limit"),
    "45-64": (COLORS["amber"],  "45-64 - Percentage", "45-64 - 95% Lower Limit", "45-64 - 95% Upper Limit"),
    "65-74": (COLORS["red"],    "65-74 - Percentage", "65-74 - 95% Lower Limit", "65-74 - 95% Upper Limit"),
    "75+":   (COLORS["purple"], "75+ - Percentage",   "75+ - 95% Lower Limit",   "75+ - 95% Upper Limit"),
}

fig4, axes4 = plt.subplots(1, 2, figsize=(14, 6))
fig4.suptitle("Q4 – How do rates differ by age group?", fontsize=14, fontweight="bold")

ax = axes4[0]
for label, (color, pct, lo_c, hi_c) in age_series.items():
    add_ci(ax, age, "Year", lo_c, hi_c, color)
    ax.plot(age["Year"], age[pct], lw=2, color=color, label=label, marker="o", ms=3)
style_ax(ax, "Diabetes rate by age group (2000–2024)", "Year", "Prevalence (%)")
ax.legend(fontsize=9)

ax2 = axes4[1]
latest_age = {lbl: age[pct].iloc[-1] for lbl, (_, pct, _, _) in age_series.items()}
bars2 = ax2.bar(latest_age.keys(), latest_age.values(),
                color=[c for c, _, _, _ in age_series.values()], width=0.55, alpha=0.85)
for bar, val in zip(bars2, latest_age.values()):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.set_ylim(0, max(latest_age.values()) + 3)
style_ax(ax2, f"Latest rates by age group ({age['Year'].iloc[-1]})", "Age group", "Prevalence (%)")

plt.tight_layout()
plt.savefig("fig4_age_groups.png", dpi=150, bbox_inches="tight")
print("Saved fig4_age_groups.png")

print(f"\nQ4 Summary (latest year {age['Year'].iloc[-1]}):")
for lbl, val in latest_age.items():
    print(f"  Age {lbl:<6} {val:.1f}%")


# ── 7. COMBINED OVERVIEW DASHBOARD ────────────────────────────────────────────
fig5, axes5 = plt.subplots(2, 2, figsize=(14, 10))
fig5.suptitle("US Diabetes Atlas – All questions at a glance", fontsize=15, fontweight="bold")

# Panel 1: National trend
ax = axes5[0, 0]
add_ci(ax, nat, "Year", "Total - 95% Lower Limit", "Total - 95% Upper Limit", COLORS["red"])
ax.plot(years, total, color=COLORS["red"], lw=2)
ax.plot(years, intercept + slope * years, "--", color=COLORS["gray"], lw=1.2)
style_ax(ax, "Q1 – National trend", "Year", "%")

# Panel 2: Education
ax = axes5[0, 1]
for label, (color, pct, lo_c, hi_c) in edu_series.items():
    ax.plot(edu["Year"], edu[pct], lw=1.8, color=color, label=label)
style_ax(ax, "Q2 – By education", "Year", "Age-adj %")
ax.legend(fontsize=8)

# Panel 3: Sex
ax = axes5[1, 0]
ax.plot(sex["Year"], sex["Male - Percentage"],   lw=1.8, color=COLORS["blue"], label="Male")
ax.plot(sex["Year"], sex["Female - Percentage"], lw=1.8, color=COLORS["pink"], label="Female")
style_ax(ax, "Q3 – By sex", "Year", "Age-adj %")
ax.legend(fontsize=8)

# Panel 4: Age groups
ax = axes5[1, 1]
for label, (color, pct, lo_c, hi_c) in age_series.items():
    ax.plot(age["Year"], age[pct], lw=1.8, color=color, label=label)
style_ax(ax, "Q4 – By age group", "Year", "%")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("fig5_dashboard_overview.png", dpi=150, bbox_inches="tight")
print("Saved fig5_dashboard_overview.png")


# ── 8. Q5 – SEABORN HEATMAP: EDUCATION × AGE INTERACTION INDEX ────────────────
# For each education/age combination, compute an interaction index:
# (education group rate / national rate) × age group rate
# This shows which demographic subgroups carry disproportionate burden.
heat_years = list(range(2000, 2025, 2))

edu_cols = {
    "< High school": "< High School - Percentage",
    "High school":   "High School - Percentage",
    "> High school": "> High School - Percentage",
}
age_cols = {
    "18-44": "18-44 - Percentage",
    "45-64": "45-64 - Percentage",
    "65-74": "65-74 - Percentage",
    "75+":   "75+ - Percentage",
}

edu_labels = list(edu_cols.keys())
age_labels  = list(age_cols.keys())

"""
This section builds a derived metric:
interaction = (education rate / national rate) * age rate

Interpretation:
- Normalizes education group vs national baseline
- Scales by age group burden
- Highlights compounded risk groups
"""

slope_matrix = pd.DataFrame(index=edu_labels, columns=age_labels, dtype=float)

for edu_lbl, edu_col in edu_cols.items():
    edu_sub = edu.set_index("Year").reindex(heat_years)[edu_col].dropna()
    for age_lbl, age_col in age_cols.items():
        age_sub = age.set_index("Year").reindex(heat_years)[age_col].dropna()
        common_years = edu_sub.index.intersection(age_sub.index)
        if len(common_years) >= 3:
            edu_vals = edu_sub.loc[common_years].values
            age_vals = age_sub.loc[common_years].values
            nat_vals = nat.set_index("Year").reindex(common_years)["Total - Percentage"].values
            interaction = np.mean((edu_vals / nat_vals) * age_vals)
            slope_matrix.loc[edu_lbl, age_lbl] = round(interaction, 2)
        else:
            slope_matrix.loc[edu_lbl, age_lbl] = np.nan

fig6, ax6 = plt.subplots(figsize=(10, 4))
fig6.suptitle(
    "Q5 – Seaborn Heatmap: Education × Age Interaction Index\n"
    "(Relative diabetes burden: education deviation × age group rate)",
    fontsize=12, fontweight="bold"
)

sns.heatmap(
    slope_matrix.astype(float),
    ax=ax6,
    annot=True,
    fmt=".2f",
    cmap="YlOrRd",
    linewidths=0.4,
    linecolor="white",
    cbar_kws={"label": "Interaction index (higher = greater burden)"},
    annot_kws={"size": 10},
)
ax6.set_xlabel("Age Group", fontsize=10)
ax6.set_ylabel("Education Level", fontsize=10)
ax6.tick_params(axis="x", labelsize=9)
ax6.tick_params(axis="y", labelsize=9, rotation=0)

plt.tight_layout()
plt.savefig("fig6_seaborn_heatmap.png", dpi=150, bbox_inches="tight")
print("Saved fig6_seaborn_heatmap.png")


# ── 9. FINAL SUMMARY ──────────────────────────────────────────────────────────

"""
This section treats written summary as data.

Pipeline:
1. Sentence tokenization → structure
2. Word tokenization → vocabulary
3. Stopword removal → signal extraction
4. Frequency counts → key themes
5. Sentiment analysis → tone classification
"""

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"""
Q1 – National trend:
  Rates rose from {total[0]:.1f}% (2000) to a peak of {total[peak_idx]:.1f}% ({years[peak_idx]}).
  Since then the rate has plateaued (~8.3–8.8%) but has NOT declined.
  Recent slope ({years[-6]}–{years[-1]}): {recent_slope:+.3f}%/yr — not doing enough right yet.

Q2 – Education:
  Adults without a high school diploma have rates roughly 2x
  higher than college-educated adults. The gap has widened
  slightly since 2000.

Q3 – Sex:
  Males have consistently higher rates than females across
  the full 2000–2024 period, though the gap has narrowed
  in recent years.

Q4 – Age groups:
  The 65–74 group carries the highest burden. Rates rise
  steeply with age. The 18–44 group is low but has been
  creeping upward since 2005 — an early-warning signal.

Q5 – Education × Age interaction (Seaborn heatmap):
  Lower education levels compound with older age to produce
  the highest burden. Adults over 65 without a high school
  diploma face the greatest combined risk, suggesting that
  education and age are strongly linked to diabetes outcomes.
""")


# ── 10. NLTK TEXT ANALYSIS OF SUMMARY FINDINGS ────────────────────────────────
print("\n" + "=" * 60)
print("NLTK TEXT ANALYSIS – Summary Findings")
print("=" * 60)

summary_text = """
Rates rose from 2000 to a peak around 2009. Since then the rate has plateaued
but has not declined. Recent trends suggest we are not doing enough right yet.
Adults without a high school diploma have rates roughly two times higher than
college-educated adults. The education gap has widened slightly since 2000.
Males have consistently higher rates than females across the full period,
though the gap has narrowed in recent years. The 65 to 74 age group carries
the highest burden. Rates rise steeply with age. The 18 to 44 age group is low
but has been creeping upward since 2005, which is an early warning signal.
Lower education levels compound with older age to produce the greatest burden.
Adults over 65 without a high school diploma face the highest combined risk,
suggesting that education and age are strongly linked to diabetes outcomes.
"""

# ── Sentence tokenization
sentences = sent_tokenize(summary_text.strip())
print(f"\nTotal sentences in summary : {len(sentences)}")

# ── Word tokenization & cleaning
tokens     = word_tokenize(summary_text.lower())
stop_words = set(stopwords.words("english"))
clean_tokens = [
    t for t in tokens
    if t.isalpha() and t not in stop_words and len(t) > 2
]
print(f"Total words (raw)          : {len(tokens)}")
print(f"Meaningful words (cleaned) : {len(clean_tokens)}")

# ── Top keyword frequencies
freq = Counter(clean_tokens)
top_keywords = freq.most_common(12)
print("\nTop 12 keywords in findings:")
for word, count in top_keywords:
    print(f"  {word:<20} {count}")

# ── VADER sentiment analysis per sentence
sia = SentimentIntensityAnalyzer()
print("\nSentiment scores per finding sentence:")
print(f"  {'Sentence (truncated)':<55} {'Compound':>9}  {'Label'}")
print("  " + "-" * 75)
for sent in sentences:
    score   = sia.polarity_scores(sent)["compound"]
    label   = "Positive" if score > 0.05 else ("Negative" if score < -0.05 else "Neutral")
    preview = (sent[:52] + "...") if len(sent) > 55 else sent
    print(f"  {preview:<55} {score:>+.3f}   {label}")

# Overall sentiment
overall = sia.polarity_scores(summary_text)
print(f"\nOverall summary sentiment  : compound = {overall['compound']:+.3f}  "
      f"(pos={overall['pos']:.2f}, neu={overall['neu']:.2f}, neg={overall['neg']:.2f})")

# ── Keyword frequency bar chart
fig7, ax7 = plt.subplots(figsize=(10, 4))
words_plot, counts_plot = zip(*top_keywords)
bar_kw = ax7.barh(words_plot[::-1], counts_plot[::-1],
                  color=COLORS["blue"], alpha=0.80)
ax7.set_xlabel("Frequency", fontsize=10)
ax7.set_title("NLTK Keyword Frequency – Key Terms in Project Findings",
              fontsize=12, fontweight="bold")
ax7.spines[["top", "right"]].set_visible(False)
for bar, cnt in zip(bar_kw, counts_plot[::-1]):
    ax7.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
             str(cnt), va="center", fontsize=9)
plt.tight_layout()
plt.savefig("fig7_nltk_keywords.png", dpi=150, bbox_inches="tight")
print("\nSaved fig7_nltk_keywords.png")


plt.show()
print("Done. All 7 figures saved as PNG files.")
