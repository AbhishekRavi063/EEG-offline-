# Cross-Subject Evaluation Report

**Generated:** 2026-02-01T00:02:02.173640

**Data source:** physionet | **Subjects:** [1, 2, 3, 4, 5] (n=5)

**Protocol:** Leave-one-subject-out — train on N-1 subjects, test on the held-out subject (model never sees test subject data).

## Per-test-subject accuracy (train on other subjects, test on this subject)

| Test subject | lda | svm |
|-------------|-------------|-------------|
| 1 | 0.578 | 0.511 |
| 2 | 0.600 | 0.600 |
| 3 | 0.533 | 0.489 |
| 4 | 0.489 | 0.511 |
| 5 | 0.556 | 0.622 |

## Cross-subject summary (mean ± std over test subjects)

| Model | Cross-subject Acc (train others, test unseen) |
|-------|-----------------------------------------------|
| lda | 0.551 ± 0.038 |
| svm | 0.547 ± 0.054 |

## Within-subject vs cross-subject comparison

| Model | Within-subject (mean) | Cross-subject (mean) | Gap |
|-------|------------------------|----------------------|-----|
| lda | 0.578 | 0.551 | -0.027 |
| svm | 0.596 | 0.547 | -0.049 |

*Within-subject:* train and test on same subject (stratified 5-fold). *Cross-subject:* train on N-1 subjects, test on left-out subject. A negative gap means the model performs worse on a new unseen subject.

## Statistical comparison (within vs cross-subject, paired over subjects)

**lda** — Within vs cross: Wilcoxon p = 0.6250, Cohen's d = 0.169. 95% CI within [0.377, 0.779], cross [0.498, 0.604].

**svm** — Within vs cross: Wilcoxon p = 0.3125, Cohen's d = 0.594. 95% CI within [0.492, 0.700], cross [0.472, 0.621].


**Config:** artifact=none, bandpass=8–30 Hz, CSP=8, feature selection, tuned models.
