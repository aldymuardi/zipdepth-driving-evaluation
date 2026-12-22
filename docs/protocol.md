# Evaluation protocol

The settings, metrics and rules below were fixed on 22 December 2026, before either model was run on the test clips or on KITTI. This file is an English version of the original document.

## 1. Settings

| Item | ZipDepth | VDA Small |
|---|---|---|
| Precision | FP32 | FP32 |
| Input for the test clips | 672x384 | 700x392 |
| Input for the KITTI sequences | 960x288 | 924x280 |
| Warm-up | 5 frames | 1 window (32 frames) |

The input sizes differ slightly because the side lengths must be multiples of 32 (ZipDepth) and 14 (VDA Small). The number of pixels differs by 6% to 7%. For KITTI, 280 is the size that the default setting of VDA Small produces for these wide images.

The settings were checked with a separate clip, CAL01, on a Tesla T4. Two runs with the same settings gave identical output for both models.

## 2. Runs

- **Video:** 3 clips x 2 models x 3 repeats = 18 runs. The order of the models alternates. Every run uses a new process, and all 18 runs were made in one session on one GPU.
- **KITTI sequences:** 2 sequences x 2 models = 4 runs.
- **KITTI Eigen:** ZipDepth with an input short side of 256, 320 and 384 pixels = 3 runs.

A run is valid when it finishes without an error, has the expected number of frames and input size, and contains no invalid values. The output of the three repeats must be identical. All 25 runs were valid.

## 3. Speed

**Included:** resizing, transfer to the GPU, the model, the alignment between windows in VDA Small, and the return to the CPU.
**Not included:** reading the video, loading the model, warm-up and saving files.

The reported value is the median of three repeats, with the lowest and highest values.

## 4. Metrics

**Ordinal accuracy.** The depth map is read at two labelled points with bilinear interpolation. The point with the larger value is nearer according to the model. Equal values count as wrong. The 95% interval is a bootstrap with 10,000 samples over whole frames, because the five pairs in one frame are related. The difference between the models is calculated on the same pairs.

**Accuracy on KITTI Eigen.** The script `scripts/eval.py` of ZipDepth is used without changes. It aligns each prediction to the LiDAR reference with one scale and one shift in inverse depth (least squares), and applies the KITTI crop, the Eigen mask and a depth range of 0.001 to 80 m.

- *AbsRel:* mean absolute error divided by the reference depth. Lower is better.
- *delta1:* share of pixels for which the ratio between prediction and reference is below 1.25. Higher is better.

**Scale stability.** For each sequence of 250 frames:

1. Align each frame separately and calculate AbsRel.
2. Align the whole sequence with one scale and one shift and calculate AbsRel.
3. Instability = result 2 minus result 1. A smaller value means a more stable scale.

## 5. Possible overlap with training data

VDA Small was trained on Virtual KITTI, and the teacher model of ZipDepth (Depth Anything V2) on Virtual KITTI 2. These synthetic datasets imitate five real KITTI drives. No official mapping was found, so the drives were identified by their number of frames. This is strong evidence, but not an official mapping.

- SEQ01 (`2011_09_26_drive_0095`) and SEQ02 (`2011_09_30_drive_0016`) are not among the five drives.
- 48 of the 652 Eigen images come from two of these drives. The accuracy is therefore also reported for the other 604 images.

## 6. Rules

- No setting or metric was changed after a test result was seen.
- All results are reported, including those in which ZipDepth is weaker.
- The three repeats measure the variation of the speed only. They are not additional data.

## 7. Analysis added later

Two analyses were added after the results were known and are marked as such in the code: the rule "the lower point is nearer", and the comparison of the KITTI input sizes per drive.
