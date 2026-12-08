# Component B — Week 4 Results (Group 5)

Six more datasets through the unchanged Step 3 pipeline (`build_results.py` is byte-identical to the Week 3 commit), the cross-dataset best-classifier table over all thirteen real datasets, and a repository that rebuilds everything from a fresh clone.

## 1. Inputs: regenerated files against Component A's manifests

Every clean CSV was rebuilt on the server from the preparing group's own script at its latest commit (Group 1 `290cf2a`, Group 7 `e08f218`) and checked before any run by `scripts/verify_input.py`. Two checks per dataset: the CSV's MD5 against the group's `manifest.csv`, and the regenerated split's `pool_idx` / `test_idx` against the split committed in the group's repository. The pipeline always reads the committed split, copied out of git. Per-dataset records are in `audit/input_audit_<id>.json`. The seven Week 3 datasets were re-checked against the current manifests too.

| dataset_id | Prepared by | Manifest MD5 | Regenerated MD5 (Linux, LF) | Compared as | MD5 | Split |
|---|---|---|---|---|---|---|
| `porto_seguro` | Group 1 | `c94546b902939de1c6dfbcd40db82ff4` | `91d06849ae1e29ce3be9d5be60e714c6` | LF→CRLF normalised | match | identical |
| `aps_failure` | Group 1 | `8562e1b048e48aeb65d559684b8cfbab` | `92cea7370d2c00c801d5c5291aa234bb` | LF→CRLF normalised | match | identical |
| `miniboone` | Group 1 | `0e32597dca9a0bb46f2e8fcdb5ce7fb2` | `e4dd12a58813e66363e27434c7ee167d` | LF→CRLF normalised | match | identical |
| `nomao` | Group 1 | `73a09b8fdbf41fde3f52b60058b7edf7` | `a24ac9c22d1e7f5dce7593339e8f9d54` | LF→CRLF normalised | match | identical |
| `higgs` | Group 1 | `af8f0e053fb649dfb25ae6c4b155a7cf` | `ce5a365b826d1f80dcd5eef9ffa640e9` | LF→CRLF normalised | match | identical |
| `online_shoppers` | Group 7 | `6d31cb99937002a6f32173f8a06df2ff` | `6d31cb99937002a6f32173f8a06df2ff` | raw | match | identical |
| `magic_gamma` | Group 7 | `29cc560f9ee144872fbede691ee3e50c` | `29cc560f9ee144872fbede691ee3e50c` | raw | match | identical |
| `credit_default` | Group 7 | `2bc02c1bb1ebff8f741e933237ec436a` | `2bc02c1bb1ebff8f741e933237ec436a` | raw | match | identical |
| `adult` | Group 1 | `f4d5087d824677a47d3d509406535c18` | `3c71bea73676ab941bdbd2c0193bc291` | LF→CRLF normalised | match | identical |
| `bank_marketing` | Group 1 | `fabc72804f2106f14a7248124b9e0581` | `5ab568a561c5e2779276de39052d27f1` | LF→CRLF normalised | match | identical |
| `covertype` | Group 1 | `228ed09df4a8f096db445be7f36ce118` | `55a900eaf85c13f0c9ff908428aaa222` | LF→CRLF normalised | match | identical |
| `diabetes130` | Group 1 | `ae483b2dbbd34bd9642993f850b8ad5d` | `e0f71e4adcaa10f0af65d1413e2e06f9` | LF→CRLF normalised | match | identical |
| `kick` | Group 1 | `f0ee2dd5c64ad6b87bdebb3f55fc7c57` | `218409f6fedd1f549b96300fa5ad4640` | LF→CRLF normalised | match | identical |

**Mismatches: none in content.** The only difference is the one already found in Week 3: Group 1 built its manifest on Windows, so its MD5s are of CRLF files, and the same scripts on Linux write LF. Turning every LF into CRLF reproduces all ten Group 1 manifest MD5s byte for byte. Resolution: `verify_input.py` applies that rule to Group 1 datasets only (`md5_rule = crlf` in `datasets.csv`), and only if the file has no CR of its own. Group 7's files match raw, even though Group 7 used numpy 2.5.3 / pandas 3.0.5 and we used numpy 2.4.6 / pandas 3.0.6, because their scripts write floats with a fixed `%.8f` format.

Two earlier worries were checked and cleared:
- **Week 3 inputs.** Our server copy of Group 7's repository was 15 commits behind when Week 3 ran. The MD5s of `magic_gamma` and `credit_default` used then equal the current manifest MD5s, so the Week 3 results stand.
- **online_shoppers.** Group 7's encoding fix (four label columns one-hot encoded, 26 → 67 features) is in the version we ran; the MD5 matches the corrected manifest.

## 2. The six runs

All six PASS `test_results_format.py`. Sample sizes skipped by the pipeline's own rule (round(n × pool prevalence) < 5) agree with the assignment table:

| dataset_id | Prevalence | Skipped n_sub | results rows | truth rows | Run (s) |
|---|---:|---|---:|---:|---:|
| `porto_seguro` | 0.036 | 50, 100 | 44,400 | 30 | 465 |
| `aps_failure` | 0.018 | 50, 100, 200 | 25,800 | 24 | 398 |
| `miniboone` | 0.282 | none | 81,600 | 42 | 499 |
| `nomao` | 0.286 | none | 81,600 | 42 | 503 |
| `higgs` | 0.470 | none | 81,600 | 42 | 494 |
| `online_shoppers` | 0.155 | none | 81,600 | 42 | 372 |

**Validator change.** `aps_failure` first FAILED the validator with "some auc values fall outside [0, 1]". Four `rf` fold scores at n = 500 were `1.0000000000000002`: folds where the forest separated the classes perfectly, and `roc_auc_score`'s trapezoid sum landed one float ULP above 1. The data and the pipeline are correct; the check was too strict. `test_results_format.py` now allows `1e-9` of rounding on the AUC range checks (`AUC_TOL`). The results files were not edited. With the fix, `aps_failure` passes and the 13 other datasets still pass.

## 3. Best classifier by sample size, all thirteen datasets

From `scripts/best_classifier_table.py` (output also in `analysis/`). Each cell is the classifier with the highest true AUC on the frozen test set at that training size, with its lead over the runner-up.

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

### Reading it

- **The crossover from the synthetic pilot holds on real data.** At n = 100 the best classifier is `rf` on 10 of 11 datasets (`svm` on bank_marketing). With abundant data it is `gb` on 10 of 13. Only covertype keeps the same winner (`rf`) from n = 50 to asymptotic.
- **The count is 10 of 11** (porto_seguro and aps_failure have no n = 100 cell). Some winners lead by less than the truth arm's 0.005 tolerance. Dropping asymptotic near-ties (magic_gamma, diabetes130, miniboone, nomao) leaves **6 of 7**. Also dropping n = 100 near-ties (kick, higgs) leaves **4 of 5**; the one dataset with the same clear winner at both ends is covertype. However strictly near-ties are filtered, the small-sample winner is usually not the population winner.
- **The switch comes late.** Of the 10 datasets that end on `gb`, five have `gb` on top by n = 2000 (higgs from n = 200, nomao from 1000, online_shoppers, adult and aps_failure at 2000); on the other five (magic_gamma, credit_default, bank_marketing, diabetes130, kick) `rf` still leads at n = 2000, the largest size studied. A study with a few hundred or even a couple of thousand samples will usually find `rf` ahead and conclude `rf` is better, when on that population `gb` is.
- **Low prevalence:** porto_seguro is the one dataset where the asymptotic winner is `logreg`, ahead by 0.009, while `rf` leads at every surviving small size.

## 4. Hand-over check

**Checked from a fresh clone** (8 December 2026, on `nano`, new clone of this repository with an empty `external/`): `./run_dataset.sh synthetic_pilot` and `./run_dataset.sh online_shoppers` (which cloned Group 7's repository itself) reproduced the committed `results_*`, `truth_*` and `stability_*` files byte for byte (`cmp`), and `STAGES="prep verify" ./run_dataset.sh nomao` cloned Group 1's repository, rebuilt the CSV and matched the manifest MD5 under the CRLF rule. The OpenML download cache on the server was already warm.

README.md lists one command per dataset, the setup from `requirements.txt`, and the machine and run time for every dataset.
