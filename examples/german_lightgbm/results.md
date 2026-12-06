# First Solution Mean Results

**Dataset**: german

## Model: lightgbm

### Per-fold (Solution 0)

| Fold | Train Cost | Train Flip | Train Invalid | Test Cost | Test Flip | Test Invalid | Solve Time |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1250 | 0.0280 | 0.1531 | 0.1299 | 0.1795 | 0.3094 | 5s |
| 2 | 0.1142 | 0.0425 | 0.1567 | 0.1065 | 0.1000 | 0.2065 | 5s |
| 3 | 0.1161 | 0.0385 | 0.1545 | 0.1202 | 0.0625 | 0.1827 | 6s |
| 4 | 0.1094 | 0.0392 | 0.1486 | 0.0993 | 0.2051 | 0.3045 | 5s |
| 5 | 0.1139 | 0.0159 | 0.1298 | 0.1197 | 0.0323 | 0.1520 | 5s |
| 6 | 0.1075 | 0.0284 | 0.1359 | 0.0963 | 0.0323 | 0.1286 | 5s |
| 7 | 0.1149 | 0.0294 | 0.1443 | 0.1235 | 0.0571 | 0.1807 | 5s |
| 8 | 0.0965 | 0.0260 | 0.1225 | 0.0960 | 0.0625 | 0.1585 | 4s |
| 9 | 0.1165 | 0.0267 | 0.1432 | 0.1216 | 0.0606 | 0.1822 | 5s |
| 10 | 0.1129 | 0.0225 | 0.1354 | 0.1063 | 0.0345 | 0.1408 | 5s |

### Overall mean (Solution 0 mean across folds)

± is the mean absolute deviation from the mean across folds.

| Metric | Value |
|---|---:|
| Train Cost | 0.1127 ± 0.0049 |
| Train Flip Failure | 0.0297 ± 0.0062 |
| Train Invalidity | 0.1424 ± 0.0092 |
| Test Cost | 0.1119 ± 0.0110 |
| Test Flip Failure | 0.0826 ± 0.0473 |
| Test Invalidity | 0.1946 ± 0.0473 |
| Solve Time | 5s |
