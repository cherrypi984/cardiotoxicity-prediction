"""
Simulate a patient cohort from the published effect sizes and fit a classifier.

This is a pipeline demonstration, not a result. Outcomes are generated from the
same odds ratios the model then recovers, so recovering them proves the code
works and nothing else. For the question that can actually be answered with
simulated data, see src/03_power_analysis.py.

Changes from the first version of this script:
  - effect sizes are read from data/cardiotoxicity_master_variants.csv rather
    than hardcoded, and the three GWAS hits now carry their published values
    (RARG 4.7, SLC28A3 0.35, UGT1A6 4.30) instead of invented ones
  - the intercept is calibrated to a stated incidence rather than set by hand
  - paths are relative, so this runs outside one particular laptop

Usage: python src/02_simulate_and_classify.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import RocCurveDisplay

N = 500
TARGET_INCIDENCE = 0.16
SEED = 42
rng = np.random.default_rng(SEED)

MAF = {"rs2229774": 0.08, "rs7853758": 0.20, "rs17863783": 0.12, "rs1137233": 0.15,
       "rs9024": 0.30, "rs2232228": 0.25, "rs17222723": 0.10, "rs45511401": 0.18,
       "rs1695": 0.35, "rs20572": 0.22, "rs1533682": 0.28, "rs1128503": 0.45,
       "rs2032582": 0.42, "rs1045642": 0.48}

panel = pd.read_csv("data/cardiotoxicity_master_variants.csv")
panel["maf"] = panel["rsID"].map(MAF)
print(f"{len(panel)} variants, "
      f"{(panel['OR_source'] == 'published').sum()} with published odds ratios")

geno = {}
for _, v in panel.iterrows():
    p, q = 1 - v["maf"], v["maf"]
    geno[v["rsID"]] = rng.choice([0, 1, 2], size=N, p=[p * p, 2 * p * q, q * q])
df = pd.DataFrame(geno)
df["age"] = np.clip(rng.normal(45, 12, N), 18, 80)
df["cumulative_dose"] = np.clip(rng.normal(300, 80, N), 100, 550)
df["baseline_lvef"] = np.clip(rng.normal(62, 5, N), 45, 75)

log_odds = np.zeros(N)
for _, v in panel.iterrows():
    log_odds += df[v["rsID"]] * np.log(v["Published_OR"])
log_odds += ((df["cumulative_dose"] - 300) / 80 * 0.6
             + (df["age"] - 45) / 12 * 0.4
             + (df["baseline_lvef"] - 62) / 5 * -0.3)

lo, hi = -12.0, 6.0
for _ in range(60):
    mid = (lo + hi) / 2
    inc = (1 / (1 + np.exp(-(log_odds + mid)))).mean()
    lo, hi = (lo, mid) if inc > TARGET_INCIDENCE else (mid, hi)
intercept = (lo + hi) / 2

prob = 1 / (1 + np.exp(-(log_odds + intercept)))
df["cardiotoxicity"] = (rng.random(N) < prob).astype(int)
cases = int(df["cardiotoxicity"].sum())
print(f"patients: {N}, cases: {cases} ({cases / N:.1%}), "
      f"calibrated intercept {intercept:.2f}")
df.to_csv("data/synthetic_patients.csv", index=False)

features = list(MAF) + ["age", "cumulative_dose", "baseline_lvef"]
X, y = df[features], df["cardiotoxicity"]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

for name, mdl in [("logistic regression",
                   LogisticRegression(max_iter=2000)),
                  ("random forest",
                   RandomForestClassifier(n_estimators=300, max_depth=5,
                                          min_samples_leaf=5,
                                          class_weight="balanced",
                                          random_state=SEED, n_jobs=-1))]:
    s = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc")
    print(f"5-fold CV AUC, {name:<20} {s.mean():.3f} +/- {s.std():.3f}")

rf = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=5,
                            class_weight="balanced", random_state=SEED, n_jobs=-1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=SEED)
rf.fit(X_tr, y_tr)

gene_of = panel.set_index("rsID")["Gene"].to_dict()
imp = pd.Series(rf.feature_importances_, index=features).sort_values()
labels = [f"{f} ({gene_of[f]})" if f in gene_of else f for f in imp.index]

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
axes[0].barh(range(len(imp)), imp.values, color="#257de0")
axes[0].set_yticks(range(len(imp))); axes[0].set_yticklabels(labels, fontsize=8)
axes[0].set_xlabel("feature importance")
axes[0].set_title("What the model leans on\n"
                  "(these are the variants the simulation put in)",
                  fontsize=10, loc="left")
RocCurveDisplay.from_estimator(rf, X_te, y_te, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "--", color="#666666", lw=1)
axes[1].set_title("ROC on held-out simulated patients", fontsize=10, loc="left")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("results/fig_classifier.png", dpi=150)
print("\nwrote results/fig_classifier.png")
print("Recovering RARG, UGT1A6 and SLC28A3 here is circular: the outcomes were")
print("generated from their odds ratios. See src/03_power_analysis.py.")
