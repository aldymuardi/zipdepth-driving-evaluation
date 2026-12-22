# Stored results

These files contain the results of the 25 model runs. `src/analyse.py` reads them and recalculates all tables and figures.

| File | Content |
|---|---|
| `summary/tables.md` | All main tables in readable form |
| `summary/summary.json` | The same numbers with full precision, and the analysis added later |
| `runs.csv` | Speed, memory, temperature and output hash of the runs |
| `label_depth/*.npz` | Raw relative depth of the 10 labelled frames per clip and model |
| `kitti_eigen/*.csv` | ZipDepth errors for each of the 652 KITTI Eigen images, at three input sizes |
| `kitti_sequences/*.json` | Scale, shift and AbsRel for each frame of SEQ01 and SEQ02 |

## Names

- `ZIP` or `zipdepth`: ZipDepth. `VDA` or `vda`: Video Depth Anything Small.
- `R1` to `R3`: first to third repeat.
- `256`, `320`, `384`: short side of the model input in pixels.

## Main columns of `runs.csv`

| Column | Meaning |
|---|---|
| `pipeline_fps` | Reported speed: resizing, transfer, model, alignment and return to the CPU |
| `model_ms_per_frame` | Time per frame without resizing |
| `decode_s`, `load_model_s`, `warmup_s` | Recorded separately and not part of the reported speed |
| `peak_gpu_mb`, `peak_ram_mb` | Highest memory use |
| `output_sha256` | Hash of the complete output; identical for the three repeats |

The three KITTI Eigen runs use the original evaluation script of ZipDepth, so no speed is reported for them.

## Read a depth file

```python
import numpy as np

with np.load("results/label_depth/TEST01_zipdepth.npz") as f:
    frames, depth = f["frames"], f["depth"]

print(frames)        # frame numbers, starting from 0
print(depth.shape)   # (10, 384, 672): frame, height, width
```

A larger value means a nearer surface. The values are not metres and must not be compared between models.
