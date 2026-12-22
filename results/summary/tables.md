
### Ordinal accuracy

| Pairs | ZipDepth | VDA Small | Difference (points) | 95% CI |
|---|---|---|---|---|
| all | 126/142 (88.7%) | 125/142 (88.0%) | +0.7 | -4.9 to 5.7 |
| TEST01 | 43/46 (93.5%) | 41/46 (89.1%) | +4.3 | 0.0 to 10.4 |
| TEST02 | 40/49 (81.6%) | 45/49 (91.8%) | -10.2 | -23.4 to 0.0 |
| TEST03 | 43/47 (91.5%) | 39/47 (83.0%) | +8.5 | 0.0 to 19.6 |
| same label in 3 of 3 rounds | 115/122 (94.3%) | 112/122 (91.8%) | +2.5 | -2.4 to 7.7 |
| same label in 2 of 3 rounds | 11/20 (55.0%) | 13/20 (65.0%) | -10.0 | -33.3 to 16.7 |
| two road users | 85/95 (89.5%) | 85/95 (89.5%) | +0.0 | -6.1 to 5.9 |
| includes other object | 41/47 (87.2%) | 40/47 (85.1%) | +2.1 | -7.1 to 12.5 |

### Speed on Tesla T4, FP32

| Clip | Model | Median FPS | Range | Peak GPU memory (GB) |
|---|---|---|---|---|
| TEST01 | ZipDepth | 79.3 | 72.2-80.1 | 0.1 |
| TEST01 | VDA Small | 9.0 | 7.9-9.1 | 3.7 |
| TEST02 | ZipDepth | 80.7 | 79.7-81.3 | 0.1 |
| TEST02 | VDA Small | 8.0 | 7.9-9.0 | 3.7 |
| TEST03 | ZipDepth | 78.3 | 77.6-82.7 | 0.1 |
| TEST03 | VDA Small | 8.8 | 7.8-9.6 | 3.7 |

### Scale stability on KITTI sequences

| Sequence | Model | AbsRel, one fit per frame | AbsRel, one fit per sequence | Instability (points) |
|---|---|---|---|---|
| SEQ01 | ZipDepth | 10.73% | 11.69% | 0.96 |
| SEQ01 | VDA Small | 8.31% | 9.33% | 1.02 |
| SEQ02 | ZipDepth | 9.64% | 10.85% | 1.20 |
| SEQ02 | VDA Small | 9.43% | 10.01% | 0.58 |

### ZipDepth on KITTI Eigen

| Input short side | Images | AbsRel | delta1 | RMSE (m) |
|---|---|---|---|---|
| 256 | 652 | 9.7% | 90.7% | 4.07 |
| 256 | 604 | 9.8% | 90.4% | 4.09 |
| 256 | 48 | 8.1% | 93.5% | 3.78 |
| 320 | 652 | 11.2% | 88.3% | 4.38 |
| 320 | 604 | 11.4% | 88.1% | 4.41 |
| 320 | 48 | 9.5% | 91.9% | 3.96 |
| 384 | 652 | 12.4% | 86.1% | 4.60 |
| 384 | 604 | 12.6% | 85.8% | 4.64 |
| 384 | 48 | 10.5% | 90.3% | 4.11 |
