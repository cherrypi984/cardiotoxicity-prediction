"""
How well could a variant panel predict anthracycline cardiotoxicity, at best?

02_simulate_and_classify.py trains a classifier on a simulated cohort and
reports an AUC. That number says nothing about real patients, because the
outcomes were generated from the same effect sizes the model recovers.

The question worth asking instead is a ceiling question. If the published odds
ratios are correct, and we had a perfect model and unlimited patients, how good
could genotype-based prediction of cardiotoxicity get?

That ceiling is computable. Simulate a very large cohort from the published
effect sizes, then score each patient by their TRUE risk probability (the
quantity the simulation used to draw their outcome). No model can beat that.
The AUC of the true probability is the Bayes-optimal AUC for this variant panel.

Three ceilings are reported:
  genetics only      what the 14 variants can do on their own
  clinical only      age, cumulative dose, baseline LVEF
  genetics+clinical  both together

Then a learning curve: how large a real cohort would have to be for a fitted
model to approach the ceiling. This is the number that matters if you are
deciding whether to apply for cohort access.

Usage: python src/03_power_analysis.py
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

RNG = np.random.default_rng(42)
PANEL = "data/cardiotoxicity_master_variants.csv"
BIG_N = 200_000
TARGET_INCIDENCE = 0.16   # clinical ACT in the paediatric cohorts these ORs come from

# The odds ratios used in the first version of this project, before the
# citations were checked. They were plausible-looking guesses, not published
# values. Kept here because comparing them to the published set is the point.
V1_ORS = {"rs2229774": 3.8, "rs7853758": 0.5, "rs17863783": 2.1}

# Approximate European allele frequencies. These are order-of-magnitude values
# taken from the source publications and dbSNP, not programmatically retrieved
# from gnomAD. They are inputs to a simulation, not data.
MAF = {
    "rs2229774": 0.08, "rs7853758": 0.20, "rs17863783": 0.12, "rs1137233": 0.15,
    "rs9024": 0.30, "rs2232228": 0.25, "rs17222723": 0.10, "rs45511401": 0.18,
    "rs1695": 0.35, "rs20572": 0.22, "rs1533682": 0.28, "rs1128503": 0.45,
    "rs2032582": 0.42, "rs1045642": 0.48,
}

panel = pd.read_csv(PANEL)
panel["maf"] = panel["rsID"].map(MAF)
print(f"panel: {len(panel)} variants, "
      f"{(panel['OR_source'] == 'published').sum()} with published odds ratios\n")

def calibrate_intercept(gen, clin, target):
    """Find the intercept that produces the target incidence."""
    lo, hi = -12.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        inc = (1 / (1 + np.exp(-(gen + clin + mid)))).mean()
        lo, hi = (lo, mid) if inc > target else (mid, hi)
    return (lo + hi) / 2


def simulate(n, rng, or_override=None, intercept=None):
    """Draw a cohort under Hardy-Weinberg, build true risk, draw outcomes."""
    g = {}
    for _, v in panel.iterrows():
        p, q = 1 - v["maf"], v["maf"]
        g[v["rsID"]] = rng.choice([0, 1, 2], size=n, p=[p * p, 2 * p * q, q * q])
    df = pd.DataFrame(g)
    df["age"] = np.clip(rng.normal(45, 12, n), 18, 80)
    df["cumulative_dose"] = np.clip(rng.normal(300, 80, n), 100, 550)
    df["baseline_lvef"] = np.clip(rng.normal(62, 5, n), 45, 75)

    gen = np.zeros(n)
    for _, v in panel.iterrows():
        odds = (or_override or {}).get(v["rsID"], v["Published_OR"])
        gen += df[v["rsID"]] * np.log(odds)
    clin = ((df["cumulative_dose"] - 300) / 80 * 0.6
            + (df["age"] - 45) / 12 * 0.4
            + (df["baseline_lvef"] - 62) / 5 * -0.3)

    if intercept is None:
        intercept = calibrate_intercept(gen, clin, TARGET_INCIDENCE)
    true_logodds = gen + clin + intercept
    prob = 1 / (1 + np.exp(-true_logodds))
    df["cardiotoxicity"] = (rng.random(n) < prob).astype(int)
    return df, prob, gen.values, clin.values

print(f"Simulating {BIG_N:,} patients to measure the ceiling...")
big, prob, gen, clin = simulate(BIG_N, RNG)
y = big["cardiotoxicity"].values
print(f"cardiotoxicity incidence in simulation: {y.mean():.1%}\n")

print("CEILING (Bayes-optimal AUC, unbeatable by any model at any sample size)")
ceilings = {
    "genetics only": roc_auc_score(y, gen),
    "clinical only": roc_auc_score(y, clin),
    "genetics + clinical": roc_auc_score(y, prob),
}
for k, v in ceilings.items():
    print(f"  {k:<22} AUC = {v:.3f}")

print("""
Read that carefully. The genetics-only ceiling is what a perfect model would
reach with infinite patients, given these published effect sizes. A real study
cannot do better than this number; it can only approach it.
""")

print("""SAME PIPELINE, DIFFERENT EFFECT SIZES
The first version of this project used invented odds ratios for the three GWAS
hits. Swapping them for the published values, and changing nothing else:
""")
print(f"{'effect sizes used':<34}{'RARG':>7}{'SLC28A3':>9}{'UGT1A6':>8}"
      f"{'genetics AUC':>14}")
for label, override in [("published (Aminkeng, Visscher)", None),
                        ("v1 of this project (invented)", V1_ORS)]:
    d, p_, g_, c_ = simulate(BIG_N, np.random.default_rng(7), override)
    yy = d["cardiotoxicity"].values
    o = override or dict(zip(["rs2229774", "rs7853758", "rs17863783"],
                             panel.set_index("rsID").loc[
                                 ["rs2229774", "rs7853758", "rs17863783"],
                                 "Published_OR"]))
    print(f"{label:<34}{o['rs2229774']:>7.2f}{o['rs7853758']:>9.2f}"
          f"{o['rs17863783']:>8.2f}{roc_auc_score(yy, g_):>14.3f}")

print("""
The reported performance of this kind of model is set by the parameters chosen
for the simulation, not by anything measured. That is the finding.
""")

print("LEARNING CURVE (5-fold CV AUC on genotypes + clinical, by cohort size)")
print(f"{'N':>8}{'cases':>8}{'Logistic':>11}{'RandomForest':>15}")
rows = []
feats = list(MAF) + ["age", "cumulative_dose", "baseline_lvef"]
for n in [250, 500, 1000, 2500, 5000, 10000]:
    df, _, _, _ = simulate(n, np.random.default_rng(1))
    X, yy = df[feats], df["cardiotoxicity"]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    lr = cross_val_score(LogisticRegression(max_iter=2000, C=1.0),
                         X, yy, cv=cv, scoring="roc_auc").mean()
    rf = cross_val_score(RandomForestClassifier(n_estimators=300, max_depth=5,
                                                min_samples_leaf=5,
                                                class_weight="balanced",
                                                random_state=0, n_jobs=-1),
                         X, yy, cv=cv, scoring="roc_auc").mean()
    print(f"{n:>8}{int(yy.sum()):>8}{lr:>11.3f}{rf:>15.3f}")
    rows.append(dict(n=n, cases=int(yy.sum()), logistic=lr, random_forest=rf))

out = pd.DataFrame(rows)
out.to_csv("results/learning_curve.csv", index=False)
pd.DataFrame([ceilings]).T.rename(columns={0: "bayes_auc"}).to_csv("results/ceilings.csv")

gap = ceilings["genetics + clinical"] - out["logistic"].iloc[1]
print(f"""
At N = 500, the size of the cohort in 02_simulate_and_classify.py, a fitted
model sits {gap:.3f} AUC below the ceiling. Most of the gap closes by a few
thousand patients, which is larger than the discovery cohorts these effect
sizes came from.

Wrote results/learning_curve.csv and results/ceilings.csv
""")
