| config | seeds | test gain vs FV2+P | vs FV2+P2 [95% CI] | seed sd | worst seed | OOD vs FV2+P2 | TC2 learned/FV2+P2 | RH4 learned/FV2+P2 | analytic wins |
|---|---|---|---|---|---|---|---|---|---|
| s3_gnn_structured_L0_rot | 5 | 22.1% | 21.6% [21.3, 22.0] | 0.3 | 21.1% | 19.9% | 2.29 | 1.05 | TC2 0/5, RH4 0/5 |
| s3_gnn_structured_L1_holdgeo | 3 | 66.2% | 65.7% [64.9, 66.4] | 0.1 | 65.5% | 57.0% | 6.07 | 0.60 | TC2 0/3, RH4 3/3 |
| s3_gnn_structured_L1_holdnone | 3 | 66.9% | 66.3% [65.6, 67.0] | 0.2 | 66.1% | 57.7% | 6.14 | 0.45 | TC2 0/3, RH4 3/3 |
| s3_gnn_structured_L1_holdrh | 3 | 66.5% | 66.0% [65.2, 66.7] | 0.2 | 65.8% | 57.3% | 6.07 | 0.73 | TC2 0/3, RH4 2/3 |
| s3_gnn_structured_L1_rot | 5 | 65.9% | 65.4% [64.8, 65.9] | 0.3 | 64.9% | 56.7% | 6.31 | 0.95 | TC2 0/5, RH4 4/5 |
| s3_gnn_structured_L2_f25 | 3 | 68.4% | 66.6% [64.8, 68.2] | 0.7 | 65.9% | 48.3% | 13.71 | 2.80 | TC2 0/3, RH4 0/3 |
| s3_gnn_structured_L2_f50 | 2 | 84.1% | 83.2% [82.7, 83.6] | 0.4 | 82.8% | 65.9% | 14.02 | 0.66 | TC2 0/2, RH4 2/2 |
| s3_gnn_structured_L2_holdgeo | 2 | 85.0% | 84.2% [83.7, 84.6] | 0.0 | 84.2% | 81.6% | 13.74 | 0.42 | TC2 0/2, RH4 2/2 |
| s3_gnn_structured_L2_holdnone | 1 | 85.0% | 84.1% [83.5, 84.8] | n/a | 84.1% | 81.7% | 13.39 | 0.37 | TC2 0/1, RH4 1/1 |
| s3_gnn_structured_L2_holdrh | 1 | 84.9% | 84.0% [83.4, 84.7] | n/a | 84.0% | 81.5% | 13.64 | 0.43 | TC2 0/1, RH4 1/1 |
| s3_sfno_structured_L0_w32_P_cart_e40 | 5 | 12.8% | 12.3% [11.9, 12.7] | 0.0 | 12.3% | 13.1% | 0.57 | 0.87 | TC2 5/5, RH4 5/5 |
| s3_sfno_structured_L0_w32_P_latlon_e100 | 5 | 12.5% | 12.0% [11.5, 12.5] | 0.0 | 12.0% | 13.1% | 3.51 | 0.76 | TC2 0/5, RH4 5/5 |
| s3_sfno_structured_L0_w32_P_latlon_e40 | 4 | 12.4% | 11.9% [11.4, 12.4] | 0.1 | 11.8% | 13.0% | 3.30 | 0.82 | TC2 0/4, RH4 4/4 |

Gains are 1 - error(learned)/error(reference) for the heat flux, paired per snapshot; CI by bootstrap over (seed, run) blocks.
