"""Calcio Lab simulated-data analysis. Seed fixed for reproducibility."""
# Install dependencies if not already installed:
# pip install numpy pandas matplotlib scipy scikit-learn

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (roc_auc_score, confusion_matrix, accuracy_score,
                             precision_score, recall_score, mean_squared_error,
                             mean_absolute_error, r2_score)

import os
from pathlib import Path
OUT = os.environ.get("CALCIO_OUT", r"C:\Users\redst\Downloads\Classes\Fall 2026\Data Sci Applications and Tech")
Path(OUT).mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
N = 620

# ---------------------------------------------------------------- simulate
programs = ["Individual Training", "Small Group", "Club/School Partnership", "Match Analysis Package"]
prog_p = [0.28, 0.30, 0.27, 0.15]
prog = rng.choice(programs, N, p=prog_p)
sessions_mu = {"Individual Training": 5.0, "Small Group": 6.0, "Club/School Partnership": 4.5, "Match Analysis Package": 3.0}
price_mu = {"Individual Training": 380, "Small Group": 260, "Club/School Partnership": 210, "Match Analysis Package": 150}
sessions = np.clip(np.round([rng.normal(sessions_mu[p], 1.8) for p in prog]), 1, 12).astype(int)
price = np.round([rng.normal(price_mu[p], 25) for p in prog] , -1).clip(80)
age = np.clip(np.round(rng.normal(13, 2.6, N)), 8, 18).astype(int)
coach = rng.choice(["C1", "C2", "C3", "C4"], N, p=[0.3, 0.3, 0.2, 0.2])
sources = ["Referral", "Instagram", "Club/School Partner", "Website", "Walk-in/Other"]
lead_p = {"Individual Training": [0.35, 0.25, 0.05, 0.20, 0.15], "Small Group": [0.30, 0.30, 0.08, 0.20, 0.12],
          "Club/School Partnership": [0.10, 0.10, 0.55, 0.10, 0.15], "Match Analysis Package": [0.20, 0.35, 0.10, 0.25, 0.10]}
lead = np.array([rng.choice(sources, p=lead_p[p]) for p in prog])
start = pd.to_datetime("2024-11-01") + pd.to_timedelta(rng.integers(0, 640, N), unit="D")
baseline = np.clip(np.round(rng.normal(5.2, 1.3, N), 1), 1, 10)

prog_eff = {"Individual Training": 1.55, "Small Group": 1.15, "Club/School Partnership": 0.75, "Match Analysis Package": 0.45}
coach_gen = {"C1": 1.25, "C2": 1.0, "C3": 0.75, "C4": 1.1}


def true_gain(months, i):
    base = prog_eff[prog[i]] + 0.10 * (sessions[i] - 5)
    base += 0.12 * (13 - age[i]) / 3  # younger players grow faster (natural growth)
    base -= 0.22 * (baseline[i] - 5.2)  # ceiling effect
    base *= coach_gen[coach[i]]
    return max(base, 0.05) * np.log1p(months) / np.log1p(8)


# first-checkpoint gain (about 10 weeks) and a retention outcome driven by it
first_gain = np.array([true_gain(2.5, i) + rng.normal(0, 0.35) for i in range(N)])
lead_eff = {"Referral": 0.65, "Instagram": -0.55, "Club/School Partner": 0.55, "Website": 0.0, "Walk-in/Other": -0.35}
prog_ret = {"Individual Training": 0.15, "Small Group": 0.0, "Club/School Partnership": 0.45, "Match Analysis Package": -0.35}
z = (-0.35 + 0.24 * (sessions - 5) + 0.9 * (first_gain - first_gain.mean())
     + np.array([lead_eff[s] for s in lead]) + np.array([prog_ret[p] for p in prog])
     - 0.004 * (price - 250) - 0.03 * (age - 13))
p_stay = 1 / (1 + np.exp(-z))
stayed = rng.random(N) < p_stay
months = np.where(stayed, rng.integers(7, 19, N), rng.integers(2, 8, N))
n_checks = np.clip((months * 4.33 // 10).astype(int), 1, 5)

rows = []
for i in range(N):
    rows.append(dict(PlayerID=f"P{1000 + i}", Age=age[i], CoachID=coach[i], ProgramType=prog[i],
                     SessionsPerMonth=sessions[i], PackagePrice=price[i], LeadSource=lead[i],
                     EnrollDate=start[i], BaselineScore=baseline[i], MonthsEnrolled=months[i],
                     FirstCheckpointGain=round(first_gain[i], 2),
                     LatestScore=round(float(baseline[i] + true_gain(months[i], i) + rng.normal(0, 0.45)), 1),
                     Checkpoints=int(n_checks[i]), ReEnrolled="Yes" if stayed[i] else "No"))
clean_truth = pd.DataFrame(rows)
clean_truth["LatestScore"] = clean_truth["LatestScore"].clip(1, 10)
clean_truth["FirstScore"] = (clean_truth["BaselineScore"] + clean_truth["FirstCheckpointGain"]).clip(1, 10).round(1)

# ---------------------------------------------------------------- inject mess (raw export)
raw = clean_truth.copy()
raw = raw.drop(columns=["FirstCheckpointGain"])
raw["EnrollDate"] = raw["EnrollDate"].dt.strftime("%Y-%m-%d")
# mixed date formats
idx = rng.choice(N, 140, replace=False)
raw.loc[idx[:70], "EnrollDate"] = pd.to_datetime(raw.loc[idx[:70], "EnrollDate"]).dt.strftime("%m/%d/%Y")
raw.loc[idx[70:], "EnrollDate"] = pd.to_datetime(raw.loc[idx[70:], "EnrollDate"]).dt.strftime("%d %b %Y")
# label variants
variants = {"Individual Training": ["individual", "1-on-1", "Individual training ", "INDIVIDUAL TRAINING"],
            "Small Group": ["small group", "Small group ", "SmallGroup"],
            "Club/School Partnership": ["Club Partnership", "club/school partnership", "School Partnership"],
            "Match Analysis Package": ["match analysis", "Match Analysis ", "Match analysis pkg"]}
vi = rng.choice(N, 190, replace=False)
for j in vi:
    raw.loc[j, "ProgramType"] = rng.choice(variants[raw.loc[j, "ProgramType"]])
lv = {"Instagram": ["instagram", "IG", "Insta"], "Referral": ["referral ", "Friend/Referral", "referral"],
      "Website": ["website", "web"], "Club/School Partner": ["club partner", "School Partner"],
      "Walk-in/Other": ["walk-in", "Other"]}
li = rng.choice(N, 150, replace=False)
for j in li:
    raw.loc[j, "LeadSource"] = rng.choice(lv[raw.loc[j, "LeadSource"]])
# missing values
raw.loc[rng.choice(N, int(0.15 * N), replace=False), "LeadSource"] = np.nan
# first checkpoint score missing more often for early leavers
miss_prob = np.where(raw["ReEnrolled"] == "No", 0.20, 0.04)
raw.loc[rng.random(N) < miss_prob, "FirstScore"] = np.nan
raw.loc[rng.choice(N, 20, replace=False), "Age"] = np.nan
raw.loc[rng.choice(N, 28, replace=False), "PackagePrice"] = np.nan
# invalid scores
raw.loc[rng.choice(N, 7, replace=False), "LatestScore"] = [11.5, 12.0, 0.0, -1.0, 15.0, 11.0, 0.0]
# duplicates (full + repeated PlayerID with a stale row)
dups_full = raw.sample(22, random_state=1)
dups_id = raw.sample(14, random_state=2).copy()
dups_id["LatestScore"] = (dups_id["LatestScore"] - 0.7).round(1)
raw = pd.concat([raw, dups_full, dups_id]).sample(frac=1, random_state=3).reset_index(drop=True)
raw.to_csv(f"{OUT}/calcio_lab_raw_simulated.csv", index=False)

metrics = {"raw_rows": int(len(raw)), "raw_cols": int(raw.shape[1])}
metrics["raw_missing"] = {k: int(v) for k, v in raw.isna().sum().items() if v > 0}
metrics["full_dup_rows"] = int(raw.duplicated().sum())
metrics["dup_playerids"] = int(raw.duplicated(subset="PlayerID").sum())
metrics["program_labels_raw"] = int(raw["ProgramType"].nunique())
metrics["lead_labels_raw"] = int(raw["LeadSource"].nunique())

# ---------------------------------------------------------------- clean
df = raw.copy()
df = df.drop_duplicates()
df = raw.drop_duplicates().drop_duplicates(subset="PlayerID", keep="first").reset_index(drop=True)
metrics["rows_after_dedup"] = int(len(df))


def norm_prog(s):
    t = str(s).strip().lower()
    if "indiv" in t or "1-on-1" in t: return "Individual Training"
    if "small" in t: return "Small Group"
    if "club" in t or "school" in t: return "Club/School Partnership"
    if "match" in t: return "Match Analysis Package"
    return np.nan


def norm_lead(s):
    if pd.isna(s): return "Unknown"
    t = str(s).strip().lower()
    if t in ("instagram", "ig", "insta"): return "Instagram"
    if "referral" in t: return "Referral"
    if t in ("website", "web"): return "Website"
    if "club" in t or "school" in t: return "Club/School Partner"
    return "Walk-in/Other"


df["ProgramType"] = df["ProgramType"].map(norm_prog)
df["LeadSource"] = df["LeadSource"].map(norm_lead)
df["EnrollDate"] = pd.to_datetime(df["EnrollDate"], format="mixed", errors="coerce")
metrics["unparsed_dates"] = int(df["EnrollDate"].isna().sum())
bad = (df["LatestScore"] < 1) | (df["LatestScore"] > 10)
metrics["invalid_scores"] = int(bad.sum())
df.loc[bad, "LatestScore"] = np.nan
metrics["lead_unknown_share"] = float((df["LeadSource"] == "Unknown").mean())
# impute
df["FirstScoreMissing"] = df["FirstScore"].isna().astype(int)
med_gain = (df["FirstScore"] - df["BaselineScore"]).groupby(df["ProgramType"]).transform("median")
df["FirstScore"] = df["FirstScore"].fillna(df["BaselineScore"] + med_gain)
df["Age"] = df["Age"].fillna(df["Age"].median())
df["PackagePrice"] = df["PackagePrice"].fillna(df.groupby("ProgramType")["PackagePrice"].transform("median"))
# latest score invalid -> drop for regression only
df["FirstGain"] = (df["FirstScore"] - df["BaselineScore"]).round(2)
df["ScoreImprovement"] = (df["LatestScore"] - df["BaselineScore"]).round(2)
df["Left"] = (df["ReEnrolled"] == "No").astype(int)
df.to_csv(f"{OUT}/calcio_lab_clean_simulated.csv", index=False)
metrics["clean_rows"] = int(len(df))
metrics["remaining_missing_ex_improvement"] = int(df.drop(columns=["ScoreImprovement", "LatestScore"]).isna().sum().sum())
metrics["retention_rate"] = float((df["ReEnrolled"] == "Yes").mean())
metrics["mean_improvement"] = float(df["ScoreImprovement"].mean())

# ---------------------------------------------------------------- EDA numbers
imp_by_prog = df.groupby("ProgramType")["ScoreImprovement"].agg(["mean", "median", "count", "std"]).sort_values("mean", ascending=False)
metrics["improve_by_program"] = {k: {kk: round(float(vv), 2) for kk, vv in v.items()} for k, v in imp_by_prog.iterrows()}
groups = [g["ScoreImprovement"].dropna().values for _, g in df.groupby("ProgramType")]
f, pval = stats.f_oneway(*groups)
metrics["anova_improve_by_program"] = {"F": round(float(f), 2), "p": float(pval)}

ret_by_lead = df.groupby("LeadSource")["Left"].agg(lambda s: 1 - s.mean()).sort_values(ascending=False)
lead_n = df["LeadSource"].value_counts()
metrics["retention_by_lead"] = {k: {"rate": round(float(v), 3), "n": int(lead_n[k])} for k, v in ret_by_lead.items()}
ct = pd.crosstab(df["LeadSource"], df["ReEnrolled"])
chi2, p_chi, _, _ = stats.chi2_contingency(ct)
metrics["chi2_lead_vs_retention"] = {"chi2": round(float(chi2), 2), "p": float(p_chi)}

df["SessionBand"] = pd.cut(df["SessionsPerMonth"], bins=[0, 3, 5, 7, 12], labels=["1-3", "4-5", "6-7", "8+"])
ret_by_band = df.groupby("SessionBand", observed=True)["ReEnrolled"].apply(lambda s: (s == "Yes").mean())
band_n = df["SessionBand"].value_counts()
metrics["retention_by_sessions"] = {str(k): {"rate": round(float(v), 3), "n": int(band_n[k])} for k, v in ret_by_band.items()}

ret_by_prog = df.groupby("ProgramType")["ReEnrolled"].apply(lambda s: (s == "Yes").mean())
metrics["retention_by_program"] = {k: round(float(v), 3) for k, v in ret_by_prog.items()}

cd = df.groupby("CoachID")["ScoreImprovement"].mean()
metrics["improve_by_coach"] = {k: round(float(v), 2) for k, v in cd.items()}
metrics["corr_sessions_improve"] = round(float(df[["SessionsPerMonth", "ScoreImprovement"]].corr().iloc[0, 1]), 2)
metrics["corr_age_improve"] = round(float(df[["Age", "ScoreImprovement"]].corr().iloc[0, 1]), 2)

metrics["price_by_program"] = {k: round(float(v), 0) for k, v in df.groupby("ProgramType")["PackagePrice"].mean().items()}
metrics["improve_per_100usd"] = {k: round(float(imp_by_prog.loc[k, "mean"] / metrics["price_by_program"][k] * 100), 2) for k in imp_by_prog.index}
metrics["sessions_by_program"] = {k: round(float(v), 1) for k, v in df.groupby("ProgramType")["SessionsPerMonth"].mean().items()}
# ---------------------------------------------------------------- plotting style
NAVY, GREY, ACC = "#1F3864", "#B8C0CA", "#E07B00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555", "axes.titleweight": "bold",
                     "axes.titlesize": 13})


def bar_chart(labels, vals, ns, overall, title, ylabel, fname, fmt, xlabel, ymax=None):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    cols = [NAVY if v == max(vals) else GREY for v in vals]
    bars = ax.bar(labels, vals, color=cols, width=0.62)
    for b, v, n in zip(bars, vals, ns):
        ax.text(b.get_x() + b.get_width() / 2, v + (max(vals) * 0.02), fmt(v), ha="center", va="bottom", fontweight="bold", zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
        ax.text(b.get_x() + b.get_width() / 2, max(vals) * 0.03, f"n = {n}", ha="center", va="bottom", color="white" if b.get_facecolor()[0] < 0.5 else "#333", fontsize=9)
    ln = ax.axhline(overall[0], color="#444", ls="--", lw=1.3, label=overall[1])
    ax.legend(handles=[ln], loc="upper right", bbox_to_anchor=(1.0, -0.17), frameon=False, fontsize=10)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, ymax or max(vals) * 1.18)
    ax.grid(False)
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{fname}", dpi=200, bbox_inches="tight")
    plt.close(fig)


short = {"Individual Training": "Individual", "Small Group": "Small Group", "Club/School Partnership": "Club/School", "Match Analysis Package": "Match Analysis"}
top = imp_by_prog.iloc[0]
bar_chart([short[k] for k in imp_by_prog.index], imp_by_prog["mean"].round(2).values, imp_by_prog["count"].astype(int).values,
          (df["ScoreImprovement"].mean(), f"All players: +{df['ScoreImprovement'].mean():.2f}"),
          "Individual training delivers the biggest gain", "Avg. improvement (score points, 1-10 scale)",
          "fig1_improvement_by_program.png", lambda v: f"+{v:.2f}", "Program type")

rl = ret_by_lead.drop("Unknown", errors="ignore")
bar_chart(list(rl.index), (rl.values * 100).round(1), [int(lead_n[k]) for k in rl.index],
          (metrics["retention_rate"] * 100, f"All players: {metrics['retention_rate']*100:.0f}%"),
          "Referral and partner customers re-enroll most", "Re-enrollment rate (%)", "fig2_retention_by_lead.png",
          lambda v: f"{v:.0f}%", "Lead source", ymax=100)

bar_chart(list(ret_by_band.index.astype(str)), (ret_by_band.values * 100).round(1), [int(band_n[k]) for k in ret_by_band.index],
          (metrics["retention_rate"] * 100, f"All players: {metrics['retention_rate']*100:.0f}%"),
          "More sessions per month, higher re-enrollment", "Re-enrollment rate (%)", "fig3_retention_by_sessions.png",
          lambda v: f"{v:.0f}%", "Sessions attended per month", ymax=100)
# fig3: highlight highest band last; fix colors to highlight the highest bar

# distribution of improvement (histogram) with median
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(df["ScoreImprovement"].dropna(), bins=24, color=GREY, edgecolor="white")
ax.axvline(df["ScoreImprovement"].median(), color=NAVY, lw=2)
ax.text(df["ScoreImprovement"].median() + 0.05, ax.get_ylim()[1] * 0.92, f"Median: +{df['ScoreImprovement'].median():.2f}", color=NAVY, fontweight="bold")
ax.set_title("Most players gain 0 to 2 points; some do not improve", loc="left")
ax.set_xlabel("Score improvement, baseline to latest checkpoint (points)")
ax.set_ylabel("Number of players")
ax.grid(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_improvement_distribution.png", dpi=200); plt.close(fig)

# box plot improvement by program
fig, ax = plt.subplots(figsize=(8, 4.2))
order = list(imp_by_prog.index)
bp = ax.boxplot([df.loc[df.ProgramType == p, "ScoreImprovement"].dropna() for p in order], 
                patch_artist=True, medianprops=dict(color="white", lw=2), flierprops=dict(marker="o", markersize=3, markerfacecolor="#888", markeredgecolor="#888"))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor(NAVY if i == 0 else GREY); b.set_edgecolor("#555")
ax.set_xticklabels([short[p] for p in order])
ax.set_ylabel("Score improvement (points)"); ax.set_xlabel("Program type")
ax.set_title("Programs differ in typical gain and in spread", loc="left"); ax.grid(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_boxplot_program.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------- retention modeling
cat = ["ProgramType", "LeadSource"]
num = ["SessionsPerMonth", "Age", "PackagePrice", "BaselineScore", "FirstGain"]
X = df[cat + num]
y = df["Left"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore", drop="first"), cat),
                         ("n", StandardScaler(), num)])
lr = Pipeline([("p", pre), ("m", LogisticRegression(max_iter=1000))])
pre_t = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", "passthrough", num)])
dt = Pipeline([("p", pre_t), ("m", DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=42))])
skf = StratifiedKFold(5, shuffle=True, random_state=42)
res = {}
for name, mdl in [("Logistic regression", lr), ("Decision tree", dt)]:
    cv = cross_val_score(mdl, Xtr, ytr, cv=skf, scoring="roc_auc")
    mdl.fit(Xtr, ytr)
    pr = mdl.predict_proba(Xte)[:, 1]
    res[name] = dict(cv_auc=round(float(cv.mean()), 3), test_auc=round(float(roc_auc_score(yte, pr)), 3), proba=pr)
metrics["models"] = {k: {kk: vv for kk, vv in v.items() if kk != "proba"} for k, v in res.items()}
best = max(res, key=lambda k: res[k]["test_auc"])
metrics["best_model"] = best
pr = res[best]["proba"]
base_leave = float(yte.mean())
metrics["test_n"] = int(len(yte)); metrics["test_leavers"] = int(yte.sum())
metrics["baseline_leave_rate"] = round(base_leave, 3)
thr_table = {}
for t in (0.5, 0.45, 0.4, 0.35, 0.3):
    pred = (pr >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    thr_table[str(t)] = dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), acc=round(accuracy_score(yte, pred), 3),
                             precision=round(float(precision_score(yte, pred)), 3), recall=round(float(recall_score(yte, pred)), 3),
                             flagged=int(pred.sum()))
metrics["threshold_table"] = thr_table
CHOSEN = 0.40
pred = (pr >= CHOSEN).astype(int)
cm = confusion_matrix(yte, pred)
metrics["chosen_threshold"] = CHOSEN
metrics["baseline_all_stay"] = dict(recall=0.0, accuracy=round(1 - base_leave, 3))
flag_rate = float(pred.mean())
metrics["baseline_random_same_flags"] = dict(precision=round(base_leave, 3), recall=round(flag_rate, 3), flag_rate=round(flag_rate, 3))
# capacity-limited lift: call only the k% highest-risk players
order_idx = np.argsort(-pr)
yte_arr = np.asarray(yte)
lift = {}
for k in (0.15, 0.25, 0.40):
    m = int(round(k * len(pr)))
    top = yte_arr[order_idx[:m]]
    lift[str(k)] = dict(called=m, leavers_reached=int(top.sum()), precision=round(float(top.mean()), 3),
                        share_of_all_leavers=round(float(top.sum() / yte_arr.sum()), 3), lift=round(float(top.mean() / base_leave), 2))
metrics["topk_lift"] = lift

fig, ax = plt.subplots(figsize=(5.6, 4.4))
im = ax.imshow(cm, cmap="Blues")
lab = [["Correctly predicted\nto stay", "False alarm\n(predicted leave,\nactually stayed)"],
       ["Missed leaver\n(predicted stay,\nactually left)", "Caught leaver\n(predicted leave,\nactually left)"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]}\n{lab[i][j]}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else "#222", fontsize=10)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted: stay", "Predicted: leave"]); ax.set_yticklabels(["Actual: stayed", "Actual: left"])
ax.set_title(f"Confusion matrix at threshold {CHOSEN} (test set)", loc="left", fontsize=11.5)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_confusion_matrix.png", dpi=200); plt.close(fig)

# coefficients (odds ratios) for logistic regression
lr.fit(Xtr, ytr)
names = lr.named_steps["p"].get_feature_names_out()
coef = lr.named_steps["m"].coef_[0]
orr = pd.DataFrame({"feature": names, "coef": coef}).assign(odds_ratio=lambda d: np.exp(d.coef))
orr["feature"] = orr["feature"].str.replace("c__", "").str.replace("n__", "")
metrics["logit_coefs"] = {r.feature: round(float(r.odds_ratio), 2) for r in orr.itertuples()}
# permutation-style simple importance via standardized |coef|
imp = orr.assign(abs=lambda d: d.coef.abs()).sort_values("abs", ascending=False)
metrics["top_drivers"] = [(r.feature, round(float(r.coef), 2)) for r in imp.head(6).itertuples()]

# ---------------------------------------------------------------- improvement regression
dr = df.dropna(subset=["ScoreImprovement"]).copy()
catr = ["ProgramType", "CoachID"]
numr = ["SessionsPerMonth", "Age", "BaselineScore", "MonthsEnrolled"]
Xr = dr[catr + numr]; yr = dr["ScoreImprovement"]
Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(Xr, yr, test_size=0.25, random_state=42)
prer = ColumnTransformer([("c", OneHotEncoder(drop="first"), catr), ("n", "passthrough", numr)])
rg = Pipeline([("p", prer), ("m", LinearRegression())])
cvr = cross_val_score(rg, Xtr_r, ytr_r, cv=KFold(5, shuffle=True, random_state=42), scoring="r2")
rg.fit(Xtr_r, ytr_r)
pred_r = rg.predict(Xte_r)
metrics["regression"] = dict(cv_r2=round(float(cvr.mean()), 3), test_r2=round(float(r2_score(yte_r, pred_r)), 3),
                             rmse=round(float(np.sqrt(mean_squared_error(yte_r, pred_r))), 3),
                             mae=round(float(mean_absolute_error(yte_r, pred_r)), 3),
                             baseline_rmse=round(float(np.sqrt(mean_squared_error(yte_r, np.full(len(yte_r), ytr_r.mean())))), 3),
                             baseline_mae=round(float(mean_absolute_error(yte_r, np.full(len(yte_r), ytr_r.mean()))), 3),
                             n_test=int(len(yte_r)))
# bootstrap program effects (full-data fit)
fn_r = rg.named_steps["p"].get_feature_names_out()
boots = []
brng = np.random.default_rng(7)
for _ in range(600):
    ii = brng.integers(0, len(dr), len(dr))
    m = Pipeline([("p", ColumnTransformer([("c", OneHotEncoder(drop="first", categories=[sorted(dr.ProgramType.unique()), sorted(dr.CoachID.unique())]), catr), ("n", "passthrough", numr)])), ("m", LinearRegression())])
    m.fit(dr.iloc[ii][catr + numr], dr.iloc[ii]["ScoreImprovement"])
    boots.append(m.named_steps["m"].coef_)
boots = np.array(boots)
m_full = Pipeline([("p", ColumnTransformer([("c", OneHotEncoder(drop="first", categories=[sorted(dr.ProgramType.unique()), sorted(dr.CoachID.unique())]), catr), ("n", "passthrough", numr)])), ("m", LinearRegression())])
m_full.fit(dr[catr + numr], dr["ScoreImprovement"])
fnames = [s.replace("c__", "").replace("n__", "") for s in m_full.named_steps["p"].get_feature_names_out()]
coefs = m_full.named_steps["m"].coef_
metrics["reg_effects"] = {n: dict(coef=round(float(c), 3), lo=round(float(np.percentile(boots[:, k], 2.5)), 3), hi=round(float(np.percentile(boots[:, k], 97.5)), 3))
                          for k, (n, c) in enumerate(zip(fnames, coefs))}
metrics["reg_reference_program"] = sorted(dr.ProgramType.unique())[0]

fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.scatter(yte_r, pred_r, s=18, color=NAVY, alpha=0.65)
lo, hi = min(yte_r.min(), pred_r.min()), max(yte_r.max(), pred_r.max())
ax.plot([lo, hi], [lo, hi], color="#444", ls="--", lw=1.2)
ax.text(hi, lo, "Perfect prediction", ha="right", va="bottom", fontsize=9, color="#444")
ax.set_xlabel("Actual improvement (points)"); ax.set_ylabel("Predicted improvement (points)")
ax.set_title(f"Actual vs. predicted improvement (R² = {metrics['regression']['test_r2']:.2f})", loc="left", fontsize=11.5)
ax.grid(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_actual_vs_predicted.png", dpi=200); plt.close(fig)

# cost illustration of threshold choice (assumptions documented in report)
metrics["assumptions"] = dict(avg_package_value=round(float(df["PackagePrice"].mean()), 0), outreach_cost_per_call=5)

def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    return str(o)
json.dump(metrics, open(f"{OUT}/metrics.json", "w"), indent=2, default=conv)
print(json.dumps(metrics, indent=2, default=conv))