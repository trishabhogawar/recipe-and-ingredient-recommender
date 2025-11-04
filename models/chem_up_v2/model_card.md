# Model card — chem_up_v2

## Summary
- **Type**: Heterogeneous GNN (2×SAGEConv → 128-D)
- **Objective**: self-supervised link prediction (BCE + neg. sampling)
- **Notes**: category-wise focus

## Metrics
| Metric | Current | Delta vs prev |
|---|---:|---:|
| Flavor ROC-AUC | 0.9759 |  |
| Flavor AvgPrec | 0.9654 |  |
| Co-occur ROC-AUC | 0.9870 |  |
| Co-occur AvgPrec | 0.9833 |  |
| Category@1 | 0.5612 |  |
| Category@3 | 0.5046 |  |
| Category@5 | 0.4819 |  |
| Category@10 | 0.4423 |  |