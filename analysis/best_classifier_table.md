# Best classifier by sample size (truth arm)

Each cell: the classifier with the highest true AUC on the frozen test set,
with its margin over the runner-up in brackets. `—` = cell skipped
(fewer than 5 expected positives). Source: `results/<id>/truth_<id>.csv`.

| dataset | prev. | n=50 | n=100 | n=200 | n=500 | n=1000 | n=2000 | asymptotic | best at 100 ≠ asymptotic? |
|---|---:|---|---|---|---|---|---|---|---|
| magic_gamma | 0.352 | svm (+0.008) | rf (+0.009) | rf (+0.008) | rf (+0.006) | rf (+0.005) | rf (+0.004) | gb (+0.001) | **yes** (rf → gb) |
| credit_default | 0.221 | rf (+0.038) | rf (+0.034) | rf (+0.032) | rf (+0.022) | rf (+0.016) | rf (+0.011) | gb (+0.018) | **yes** (rf → gb) |
| online_shoppers | 0.155 | rf (+0.086) | rf (+0.105) | rf (+0.009) | rf (+0.005) | rf (+0.001) | gb (+0.001) | gb (+0.006) | **yes** (rf → gb) |
| adult | 0.239 | rf (+0.035) | rf (+0.029) | rf (+0.031) | rf (+0.009) | rf (+0.003) | gb (+0.000) | gb (+0.020) | **yes** (rf → gb) |
| bank_marketing | 0.117 | svm (+0.012) | svm (+0.006) | rf (+0.006) | rf (+0.015) | rf (+0.018) | rf (+0.005) | gb (+0.015) | **yes** (svm → gb) |
| covertype | 0.488 | rf (+0.023) | rf (+0.017) | rf (+0.017) | rf (+0.017) | rf (+0.015) | rf (+0.009) | rf (+0.027) | no |
| diabetes130 | 0.112 | svm (+0.006) | rf (+0.001) | rf (+0.004) | rf (+0.007) | rf (+0.012) | rf (+0.002) | gb (+0.000) | **yes** (rf → gb) |
| kick | 0.123 | rf (+0.005) | rf (+0.002) | rf (+0.016) | rf (+0.020) | rf (+0.007) | rf (+0.010) | gb (+0.011) | **yes** (rf → gb) |
| porto_seguro | 0.036 | — | — | rf (+0.009) | rf (+0.011) | rf (+0.013) | rf (+0.015) | logreg (+0.009) | N/A (n=100 skipped) |
| aps_failure | 0.018 | — | — | — | rf (+0.001) | rf (+0.002) | gb (+0.000) | gb (+0.003) | N/A (n=100 skipped) |
| miniboone | 0.282 | rf (+0.016) | rf (+0.010) | rf (+0.003) | gb (+0.002) | gb (+0.003) | gb (+0.002) | svm (+0.000) | **yes** (rf → svm) |
| nomao | 0.286 | rf (+0.031) | rf (+0.013) | rf (+0.004) | rf (+0.000) | gb (+0.001) | gb (+0.001) | gb (+0.000) | **yes** (rf → gb) |
| higgs | 0.470 | rf (+0.026) | rf (+0.002) | gb (+0.009) | gb (+0.004) | gb (+0.002) | gb (+0.001) | gb (+0.009) | **yes** (rf → gb) |

**Best classifier at n = 100 differs from the asymptotic best on 10 of 11 datasets** (magic_gamma, credit_default, online_shoppers, adult, bank_marketing, diabetes130, kick, miniboone, nomao, higgs).
Not counted, n = 100 skipped for low prevalence: porto_seguro, aps_failure.

Restricted to datasets whose asymptotic winner leads by at least 0.005 AUC (the truth arm's tolerance), the best classifier at n = 100 differs on **6 of 7** (credit_default, online_shoppers, adult, bank_marketing, kick, higgs). Asymptotic near-ties (lead < 0.005): magic_gamma, diabetes130, miniboone, nomao.

Requiring both the n = 100 winner and the asymptotic winner to lead by at least 0.005, it differs on **4 of 5** (credit_default, online_shoppers, adult, bank_marketing; same winner: covertype).
