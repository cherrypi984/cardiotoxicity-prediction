# How well could germline variants predict doxorubicin cardiotoxicity?

Anthracyclines cause irreversible cardiomyopathy in a subset of patients, and
dosing decisions are made on cumulative threshold alone. Several germline
variants have been associated with susceptibility. This project asks whether a
variant panel built from those associations could ever be clinically useful,
and answers it with a ceiling calculation rather than a classifier.

No real patient genotypes were available, so everything here is simulated. That
makes most of the usual outputs meaningless, but it makes one question
answerable: if the published effect sizes are correct, how good could
genotype-based prediction get, at best?

## Result

Simulating 200,000 patients from the published odds ratios and scoring each by
their true risk probability gives the Bayes-optimal AUC. No model can beat it.

| Predictors | Ceiling AUC |
|---|---|
| Genetics only (14 variants) | 0.780 |
| Clinical only (age, cumulative dose, baseline LVEF) | 0.667 |
| Genetics and clinical together | 0.827 |

Incidence calibrated to 16%, the clinical cardiotoxicity rate in the paediatric
cohorts these effect sizes come from.

![Learning curve](results/fig_learning_curve.png)

A fitted model needs a few thousand patients to approach that ceiling. At
N = 500 it is well short. The discovery cohorts that produced these odds ratios
were smaller still: Aminkeng et al. used 280 patients with replication in 96 and
80.

Logistic regression beats random forest at every cohort size tested. With 14
binary-coded predictors and additive effects, there is nothing for a forest to
find that a linear model misses.

## The number depends on what you put in

The first version of this project reported AUC 0.66 and treated it as a result.
That number came from odds ratios that were invented rather than looked up.
Replacing them with the published values, and changing nothing else:

![Effect size sensitivity](results/fig_effect_size_sensitivity.png)

| Effect sizes used | RARG | SLC28A3 | UGT1A6 | Genetics ceiling AUC |
|---|---|---|---|---|
| Published | 4.70 | 0.35 | 4.30 | 0.780 |
| v1 of this project (invented) | 3.80 | 0.50 | 2.10 | 0.728 |

Reported performance in a simulation study is set by the simulation's inputs.
That is the whole lesson of the first version.

## Corrected citations

The v1 variant table attributed SLC28A3 rs7853758 and UGT1A6 rs17863783 to
"Blanco et al. 2012 (Nat Genet)". That attribution was wrong on the journal, the
year and the authors. Corrected:

| Variant | Gene | Odds ratio | Source |
|---|---|---|---|
| rs2229774 | RARG | 4.7 (2.7-8.3) | Aminkeng et al., *Nat Genet* 2015;47:1079-84. [PMID 26237429](https://pubmed.ncbi.nlm.nih.gov/26237429/) |
| rs7853758 | SLC28A3 | 0.35 | Visscher et al., *J Clin Oncol* 2012;30:1422-8. [PMID 21900104](https://pubmed.ncbi.nlm.nih.gov/21900104/) |
| rs17863783 | UGT1A6 | 4.30 (1.97-9.36) | Visscher et al., *Pharmacogenomics J* 2013 |

These three have the strongest evidence of the panel and are the ones with a
published recommendation for pharmacogenomic testing in childhood cancer
patients receiving doxorubicin or daunorubicin.

The remaining eleven variants are candidate or pharmacokinetic associations from
PharmGKB. Their odds ratios in `data/cardiotoxicity_master_variants.csv` are
marked `estimate` rather than `published`, because they are plausible values
chosen for the simulation, not values taken from a paper.

## Caveats that matter more than the AUC

**These effect sizes come from children.** RARG, SLC28A3 and UGT1A6 were
identified and validated in paediatric cancer cohorts. The testing
recommendation is for childhood cancer patients specifically. Applying the same
odds ratios to adults on doxorubicin, which is what the simulation does,
assumes a transfer that has not been established.

**Published odds ratios from small discovery cohorts are usually inflated.**
Winner's curse means the true effects are probably smaller than 4.7 and 4.30,
so 0.780 is likely an overestimate of the real ceiling. The sensitivity figure
above shows how fast it falls: at RARG OR 2.5 the ceiling drops below 0.75.

**Allele frequencies are approximate.** The MAFs in the scripts are
order-of-magnitude values from the source papers and dbSNP, not retrieved from
gnomAD. v1 of this README claimed gnomAD provenance it did not have.

**A simulation cannot validate a biomarker.** Nothing here is evidence that
these variants predict cardiotoxicity in any patient. It is an argument about
what the published literature implies is achievable.

## Running it

```bash
pip install -r requirements.txt

python src/02_simulate_and_classify.py   # pipeline demo, N=500
python src/03_power_analysis.py          # ceilings and learning curve
python src/04_figures.py                 # figures
```

Run from the repo root. All paths are relative.

## Repo structure

```
data/cardiotoxicity_master_variants.csv   14 variants, sources, odds ratios
src/02_simulate_and_classify.py           cohort simulation and classifier
src/03_power_analysis.py                  Bayes ceiling and learning curve
src/04_figures.py                         regenerates both figures
results/ceilings.csv                      the three ceiling values
results/learning_curve.csv                AUC by cohort size
results/effect_size_sensitivity.csv       ceiling vs assumed RARG odds ratio
results/fig_*.png                         figures
```

## Project history

**v1.** Curated a 14-variant panel from PharmGKB and GWAS literature, simulated
a cohort of 500, trained a random forest, reported AUC 0.66 with SHAP. The
README was clear that the data were synthetic, which was right. Three things
were not: two variants were attributed to the wrong paper and journal, the odds
ratios and allele frequencies were described as published and gnomAD-derived
when they were neither, and the AUC was presented as a finding when it was a
property of the simulation's parameters.

**v2, this version.** Citations corrected against the primary literature. Odds
ratios replaced with published values where published values exist, and the rest
labelled as estimates. Incidence calibrated to a stated rate. Paths made
relative. The classifier demotes to a pipeline demonstration, and the ceiling
calculation becomes the result.

## Possible extensions

- Apply for dbGaP access and test the ceiling estimate against a real cohort.
- Redo the ceiling using effect sizes corrected for winner's curse.
- Add ancestry as a covariate using 1000 Genomes population frequencies, since
  the panel's evidence base is almost entirely European.
- Compare against a clinical-only model to see whether genotyping adds enough
  over cumulative dose and baseline LVEF to justify the test.
