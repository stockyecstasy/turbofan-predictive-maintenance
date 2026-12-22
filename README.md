# turbofan-predictive-maintenance
Predicting the remaining useful life of turbofan engines from sensor data (NASA C-MAPSS), turning those predictions into a cost-based maintenance policy, and serving the model as an API on AWS.

## Results (NASA C-MAPSS FD001)

| Model | Test RMSE (cycles) |
|---|---|
| Linear regression (14 sensors, current cycle only) | 21.90 |

Training labels are capped at 125 cycles. Test RMSE uses the last recorded cycle of each of the 100 test engines.