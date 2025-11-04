# Model card — chem_up_v1

## Summary
- **Type**: Heterogeneous GNN (2×SAGEConv → 128-D)
- **Objective**: self-supervised link prediction (BCE + neg. sampling)
- **Notes**: flavor 5.0, cooccur 0.5, 200ep

## Metrics
| Metric | Current | Delta vs prev |
|---|---:|---:|
| Flavor ROC-AUC | 0.9762 |  |
| Flavor AvgPrec | 0.9653 |  |
| Co-occur ROC-AUC | 0.9873 |  |
| Co-occur AvgPrec | 0.9841 |  |
| Category@1 | 0.5383 |  |
| Category@3 | 0.5084 |  |
| Category@5 | 0.4809 |  |
| Category@10 | 0.4347 |  |