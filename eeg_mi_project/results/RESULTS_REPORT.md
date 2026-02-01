# Baseline vs Tuned vs Tuned+ — Comparison Report

**Generated:** 2026-02-01T00:01:38.126471

**Data source:** physionet | **Subjects:** [1, 2, 3, 4, 5] (n=5)

## Baseline vs Tuned vs Tuned+ (mean ± std over subjects)

| Model | Baseline | Tuned | Tuned+ | Δ (Tuned) | Δ (Tuned+) |
|-------|----------|-------|--------|------------|------------|
| lda | 0.578±0.145 | 1.000±0.000 | 0.996±0.009 | +0.422 | +0.418 |
| svm | 0.596±0.075 | 0.978±0.014 | 0.987±0.018 | +0.382 | +0.391 |
| ts_svm | 0.609±0.120 | 0.618±0.139 | 0.613±0.153 | +0.009 | +0.004 |
| mdm | 0.502±0.110 | 0.538±0.142 | 0.533±0.146 | +0.036 | +0.031 |

**Tuned:** 8–30 Hz, CSP=8, feature selection (k≈50), LDA shrinkage, SVM C=10, RF 150 trees.

**Tuned+:** 8–32 Hz, CSP=10, feature selection (k=80), SVM C=50, RF 200 trees, XGB lr=0.03.

## Statistical comparison (paired across subjects)

**lda** — Baseline vs Tuned: Wilcoxon p = 0.0625, Cohen's d = -2.610. Baseline vs Tuned+: p = 0.0625, d = -2.578. Tuned vs Tuned+: p = 1.0000, d = 0.447. 95% CI: baseline [0.377, 0.779], tuned [1.000, 1.000], tuned+ [0.983, 1.008].

**svm** — Baseline vs Tuned: Wilcoxon p = 0.0625, Cohen's d = -4.341. Baseline vs Tuned+: p = 0.0625, d = -5.933. Tuned vs Tuned+: p = 0.7500, d = -0.351. 95% CI: baseline [0.492, 0.700], tuned [0.958, 0.997], tuned+ [0.962, 1.011].

**ts_svm** — Baseline vs Tuned: Wilcoxon p = 0.8125, Cohen's d = -0.116. Baseline vs Tuned+: p = 0.7500, d = -0.055. Tuned vs Tuned+: p = 1.0000, d = 0.183. 95% CI: baseline [0.443, 0.775], tuned [0.424, 0.811], tuned+ [0.401, 0.826].

**mdm** — Baseline vs Tuned: Wilcoxon p = 0.8125, Cohen's d = -0.243. Baseline vs Tuned+: p = 0.8125, d = -0.214. Tuned vs Tuned+: p = 1.0000, d = 0.447. 95% CI: baseline [0.349, 0.655], tuned [0.340, 0.735], tuned+ [0.331, 0.736].


## Friedman test (repeated measures across models) + Bonferroni post-hoc

Friedman (tuned acc across models): chi2 = 14.5000, p = 0.0023

  lda vs svm: p_corrected = 0.7500, significant = False
  lda vs ts_svm: p_corrected = 0.3750, significant = False
  lda vs mdm: p_corrected = 0.3750, significant = False
  svm vs ts_svm: p_corrected = 0.3750, significant = False
  svm vs mdm: p_corrected = 0.3750, significant = False
  ts_svm vs mdm: p_corrected = 0.7500, significant = False
