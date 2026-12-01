# Predicting Doxorubicin-Induced Cardiotoxicity from Germline Variants

Roughly 10–15% of patients on doxorubicin develop irreversible cardiomyopathy, but dosing decisions ignore genetic predisposition completely — everyone gets treated by cumulative threshold alone. After going through the Aminkeng 2015 and Blanco 2012 GWAS papers, I wanted to see if I could reconstruct a variant-based risk score from published associations and check whether the model recovers the same top hits the original studies found (on simulated data).

## Data Sources
- **PharmGKB** Clinical Variants + Variant Annotations (clinicalVariants.tsv, 
  var_drug_ann.tsv) - curated variant-drug-phenotype associations
- **Primary GWAS literature** - Aminkeng et al. 2015 (Nat Genet), Blanco et al. 
  2012 (Nat Genet), Wojnowski et al. 2005
- **Synthetic patient cohort** (N=500) - genotypes simulated using real minor allele frequencies from gnomAD; outcomes generated from published odds ratios. Synthetic because no real patient data is available to me.
    
## Variant Panel (14 variants, 9 genes)

| rsID | Gene | Evidence | Role |
|------|------|----------|------|
| rs2229774 | RARG | GWAS hit (Aminkeng 2015) | Retinoic acid receptor - top cardiotoxicity locus |
| rs7853758 | SLC28A3 | 2B (PharmGKB) | Nucleoside transporter - protective allele |
| rs17863783 | UGT1A6 | GWAS hit (Blanco 2012) | Drug glucuronidation |
| rs1137233 | RAC2 | Candidate | Oxidative stress pathway |
| rs9024 | CBR1 | Level 3 | Doxorubicin carbonyl reduction |
| rs2232228 | HAS3 | Level 3 | Hyaluronan synthesis |
| rs17222723 | ABCC2 | Level 3 | Efflux transporter |
| rs45511401 | ABCC1 | Level 3 | Efflux transporter |
| rs1695 | GSTP1 | Level 3 | Oxidative stress / detoxification |
| rs20572 | CBR1 | PK | Metabolism |
| rs1533682 | ABCC5 | PK | Transport |
| rs1128503 | ABCB1 | PK | Efflux |
| rs2032582 | ABCB1 | PK | Efflux |
| rs1045642 | ABCB1 | PK | Efflux |

## Results

- **5-fold CV ROC-AUC: 0.66 ± 0.05** (Random Forest, class-balanced)
- **Top genetic features: RARG > UGT1A6 > GSTP1.** This is expected, since the synthetic outcomes were generated from these variants' published odds ratios.
- SHAP shows the direction of effect matches the odds ratios used in the simulation (RARG risk allele raises predicted risk; SLC28A3 protective allele lowers it).

![Feature Importance](results/results_classifier_v2.png)
![SHAP Summary](results/shap_summary_v2.png)

## Sanity check
Because outcomes were simulated from published odds ratios, recovering these variants is expected. It shows the feature pipeline works, not that the model has predictive power on real patients. Real validation needs a real cohort.

## Connection to the doxorubicin response project
ABCB1 is a known doxorubicin efflux transporter, so high expression could mean faster drug efflux, less drug reaching cardiac tissue and potentially lower cardiotoxicity risk, but also lower tumour kill. That tradeoff - more efflux means less cardiac damage but also less tumour kill - is something I want to look at properly once I have real patient data.

## Limitations
- Synthetic cohort - outcomes generated from published ORs, not real patient data
- European MAF used for simulation - real predictions require ancestry-matched 
  frequencies
- Model trained without epistasis terms - gene-gene interactions not captured
- 0.66 AUC on synthetic data is a proof-of-concept, not a clinical claim

## Planned Extensions
- Add polygenic risk score (PRS) as clinical comparison baseline
- Incorporate ancestry as covariate using 1000 Genomes population labels
- Extend to other cardiotoxic drugs (epirubicin, cyclophosphamide)
- Apply for dbGaP phs000673 access and validate on a real cohort

## Repo Structure
```
data/
  cardiotoxicity_master_variants.csv
  synthetic_patients_v2.csv
notebooks/
  02_classifier.ipynb
src/
  classifier.py
results/
  results_classifier_v2.png
  shap_summary_v2.png
```
