# Solution Statistics & Leakage Logs

## Overall Metrics
- **Current Macro ROC-AUC:** (None)
- **Target Count:** 41

## Target-wise Statistics
| Target | ROC-AUC | Date | Notes |
|--------|---------|------|-------|
| Target_1_1 | - | - | - |

## Leakage Logs
- **Log #1:** `customer_id` excluded. No correlation between ID sequence and target found yet.
- **Log #2:** `target_i` excluded from feature set for other `target_j` to prevent cross-target leakage unless specifically engineered.

## Run 2026-03-27T18:20:11
- Mean ROC-AUC: 0.7745
