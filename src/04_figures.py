"""
Figures for the cardiotoxicity ceiling analysis.
Run after src/03_power_analysis.py. Writes into results/.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": GRID, "axes.linewidth": 1,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})

panel = pd.read_csv("data/cardiotoxicity_master_variants.csv")
curve = pd.read_csv("results/learning_curve.csv")
ceil = pd.read_csv("results/ceilings.csv", index_col=0)["bayes_auc"]

# ---------- Figure 1: learning curve against the ceiling ----------
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.axhline(ceil["genetics + clinical"], color=MUTED, ls="--", lw=1.5)
ax.text(curve["n"].iloc[-1], ceil["genetics + clinical"] + 0.004,
        f"ceiling, genetics + clinical ({ceil['genetics + clinical']:.3f})",
        ha="right", fontsize=8.5, color=MUTED)
ax.axhline(ceil["genetics only"], color=MUTED, ls=":", lw=1.5)
ax.text(curve["n"].iloc[-1], ceil["genetics only"] + 0.004,
        f"ceiling, genetics only ({ceil['genetics only']:.3f})",
        ha="right", fontsize=8.5, color=MUTED)
ax.plot(curve["n"], curve["logistic"], "-o", color=BLUE, lw=2,
        markersize=7, label="logistic regression")
ax.plot(curve["n"], curve["random_forest"], "-o", color=ORANGE, lw=2,
        markersize=7, label="random forest")
ax.set_xscale("log")
ax.set_xticks(curve["n"]); ax.set_xticklabels([f"{n:,}" for n in curve["n"]])
ax.set_xlabel("simulated cohort size")
ax.set_ylabel("5-fold cross-validated AUC")
ax.set_title("A model cannot beat the ceiling set by the published effect sizes.\n"
             "Reaching it needs thousands of patients.",
             fontsize=11, loc="left", pad=12)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.savefig("results/fig_learning_curve.png"); plt.close(fig)

# ---------- Figure 2: the ceiling depends on the assumed effect size ----------
MAF = {"rs2229774": 0.08, "rs7853758": 0.20, "rs17863783": 0.12, "rs1137233": 0.15,
       "rs9024": 0.30, "rs2232228": 0.25, "rs17222723": 0.10, "rs45511401": 0.18,
       "rs1695": 0.35, "rs20572": 0.22, "rs1533682": 0.28, "rs1128503": 0.45,
       "rs2032582": 0.42, "rs1045642": 0.48}
panel["maf"] = panel["rsID"].map(MAF)
N = 60_000

def ceiling_for(rarg_or, rng):
    g = {}
    for _, v in panel.iterrows():
        p, q = 1 - v["maf"], v["maf"]
        g[v["rsID"]] = rng.choice([0, 1, 2], size=N, p=[p * p, 2 * p * q, q * q])
    df = pd.DataFrame(g)
    gen = np.zeros(N)
    for _, v in panel.iterrows():
        odds = rarg_or if v["rsID"] == "rs2229774" else v["Published_OR"]
        gen += df[v["rsID"]] * np.log(odds)
    lo, hi = -12.0, 6.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if (1 / (1 + np.exp(-(gen + mid)))).mean() > 0.16 else (mid, hi)
    prob = 1 / (1 + np.exp(-(gen + (lo + hi) / 2)))
    y = (rng.random(N) < prob).astype(int)
    return roc_auc_score(y, gen)

ors = np.array([1.5, 2.0, 2.5, 3.0, 3.8, 4.7, 5.5, 6.5])
aucs = [ceiling_for(o, np.random.default_rng(11)) for o in ors]

fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(ors, aucs, "-", color=BLUE, lw=2, zorder=1)
ax.scatter(ors, aucs, s=45, color=BLUE, zorder=2, edgecolor="white", linewidth=1.2)
for val, lab, col in [(3.8, "v1 of this project\n(invented)", ORANGE),
                      (4.7, "Aminkeng 2015\n(published)", AQUA)]:
    a = ceiling_for(val, np.random.default_rng(11))
    ax.scatter([val], [a], s=120, color=col, zorder=3,
               edgecolor="white", linewidth=1.6)
    ax.annotate(f"{lab}\nAUC {a:.3f}", xy=(val, a), xytext=(val - 0.1, a - 0.035),
                ha="center", fontsize=8.5, color=TEXT)
ax.set_xlabel("odds ratio assumed for RARG rs2229774")
ax.set_ylabel("ceiling AUC, genetics only")
ax.set_title("The headline number is a function of the simulation's inputs,\n"
             "not of anything measured in patients",
             fontsize=11, loc="left", pad=12)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.savefig("results/fig_effect_size_sensitivity.png"); plt.close(fig)

pd.DataFrame({"rarg_or": ors, "ceiling_auc": aucs}).to_csv(
    "results/effect_size_sensitivity.csv", index=False)
print("wrote results/fig_learning_curve.png")
print("wrote results/fig_effect_size_sensitivity.png")
