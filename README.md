# ZipDepth on driving video: an independent evaluation

This repository tests **ZipDepth**, a lightweight model that estimates relative depth from a single camera image, on driving video. The baseline is **Video Depth Anything Small (VDA Small)**, a model designed for temporally consistent video depth.

![Driving video and predicted relative depth](docs/images/demo.gif)

*Top: camera image. Bottom: relative depth predicted by ZipDepth. Red is near and blue is far. Footage: Tom Fisk / Pexels; licence plates and faces are blurred.*

The depth models were created by their original authors. This repository contributes the evaluation: a common program that runs both models under the same conditions, a set of human-labelled point pairs, the metrics, and the stored results.

## Main results

| Test | ZipDepth | VDA Small |
|---|---|---|
| Ordinal accuracy, 142 labelled point pairs | 88.7% | 88.0% |
| Speed on a Tesla T4, FP32 (median per clip) | 78-81 FPS | 8-9 FPS |
| Peak GPU memory | 0.1 GB | 3.7 GB |
| Scale instability, KITTI SEQ01 (lower is better) | 0.96 points | 1.02 points |
| Scale instability, KITTI SEQ02 (lower is better) | 1.20 points | 0.58 points |

- **Accuracy:** the test shows no clear difference. The difference is 0.7 points, with a 95% interval from -4.9 to 5.7. This is not proof that the models are equal.
- **Speed:** ZipDepth was about 8 to 10 times faster with the same precision (FP32) and a similar input size.
- **Stability:** the depth scale of ZipDepth varied more on one of the two sequences. ZipDepth processes each frame separately, while VDA Small uses information from several frames.

![Ordinal accuracy per clip](docs/images/ordinal_accuracy.png)

On the KITTI Eigen test images, ZipDepth reached an AbsRel of 9.7% with an input short side of 256 pixels and 12.4% with 384 pixels. The ZipDepth paper reports 12.3%.

All tables: [`results/summary/tables.md`](results/summary/tables.md). Method: [`docs/protocol.md`](docs/protocol.md).

## Limitations

- The output is **relative depth**. It does not give distances in metres and is not suitable for collision warning or other safety functions.
- The clip test is small: three clips, 30 labelled frames and 142 usable pairs. The differences between single clips are not conclusive.
- One person labelled all pairs, in three rounds on the same day.
- A rule without any model, "the point that is lower in the image is nearer", is already correct for 78.2% of the pairs. The ordinal accuracy should be read against this value.
- VDA Small uses FP16 by default. In a separate test with 300 frames, FP16 increased its speed from 9-10 to 14 FPS, and that of ZipDepth from 74-84 to 92 FPS.
- Both models are connected to synthetic data that imitates parts of KITTI. See section 5 of the protocol.

## Notebooks

| Notebook | Purpose | GPU |
|---|---|---|
| [`01_quickstart.ipynb`](notebooks/01_quickstart.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aldymuardi/zipdepth-driving-evaluation/blob/main/notebooks/01_quickstart.ipynb) | Estimate depth for a short video | Recommended |
| [`04_analyse_results.ipynb`](notebooks/04_analyse_results.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aldymuardi/zipdepth-driving-evaluation/blob/main/notebooks/04_analyse_results.ipynb) | Recalculate the published numbers from the stored results | No |
| [`02_prepare_kitti.ipynb`](notebooks/02_prepare_kitti.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aldymuardi/zipdepth-driving-evaluation/blob/main/notebooks/02_prepare_kitti.ipynb) | Prepare the KITTI data | No |
| [`03_run_evaluation.ipynb`](notebooks/03_run_evaluation.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aldymuardi/zipdepth-driving-evaluation/blob/main/notebooks/03_run_evaluation.ipynb) | Repeat all 25 model runs | T4 |

Start with notebook 01 to try the model, or with notebook 04 to check the results. Notebooks 02 and 03 are only needed to repeat the full experiment.

## Use on a local computer

Requirements: Python 3.10 or later, Git, FFmpeg, and an NVIDIA GPU for useful speed.

```bash
git clone https://github.com/aldymuardi/zipdepth-driving-evaluation
cd zipdepth-driving-evaluation
pip install -r requirements.txt

# Check the published numbers (no GPU needed)
python src/analyse.py --out analysis

# Run ZipDepth on a video
python src/setup_models.py --root models --models zipdepth
python src/depth_runner.py --model zipdepth --repo models/zipdepth \
    --weights models/zipdepth/checkpoints/zipdepth_base.pth \
    --video my_video.mp4 --out output/zipdepth
python src/make_video.py --video my_video.mp4 \
    --zipdepth output/zipdepth_depth.npy --out output/comparison.mp4
```

Add `--device cpu` to `depth_runner.py` when no GPU is available.

## Repository structure

```text
notebooks/   Colab notebooks 01 to 04
src/         depth_runner.py    runs one model on one video
             setup_models.py    downloads the models at fixed versions
             prepare_clips.py   cuts the test clips from the Pexels videos
             make_video.py      creates the side-by-side video
             metrics.py         ordinal accuracy and scale stability
             analyse.py         recalculates all tables and figures
data/        labels.csv         150 point pairs with the answers of three rounds
             clips.csv          sources of the clips
docs/        protocol, labelling guide, images
results/     stored results of the 25 runs, explained in results/README.md
```

## Data that are not included

- **Test clips:** download the videos listed in [`data/clips.csv`](data/clips.csv) from Pexels, then run `python src/prepare_clips.py --source DOWNLOADS --out clips`.
- **KITTI images:** notebook 02 downloads them from public sources.
- **Model weights:** they are downloaded from the original repositories and verified.

## Credits and licences

The code in this repository is available under the [MIT License](LICENSE). Other materials keep their own licences:

| Material | Authors | Licence |
|---|---|---|
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | Tosi, Bartolomei, Poggi, Mattoccia | MIT |
| [Video Depth Anything Small](https://github.com/DepthAnything/Video-Depth-Anything) | Chen et al. | Apache-2.0 |
| [KITTI](https://www.cvlibs.net/datasets/kitti/) | Geiger et al.; Uhrig et al. | CC BY-NC-SA 3.0 |
| Videos | Tom Fisk, German Korb, Altaf Shah, Jabriel (Pexels) | Pexels License |

The evaluation was prepared by Aldy Muardi as a course project at Fırat University, Türkiye. AI assistance (Claude) was used for the code, the selection of the point pairs, and the documentation. The labels were given by the author. This project is not affiliated with the authors of the models.

## References

```bibtex
@inproceedings{tosi2026zipdepth,
  title     = {ZipDepth: Bringing Lightweight Zero-Shot Monocular Depth Anywhere, on Any Device},
  author    = {Tosi, Fabio and Bartolomei, Luca and Poggi, Matteo and Mattoccia, Stefano},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}

@article{video_depth_anything,
  title   = {Video Depth Anything: Consistent Depth Estimation for Super-Long Videos},
  author  = {Chen, Sili and Guo, Hengkai and Zhu, Shengnan and Zhang, Feihu and Huang, Zilong and Feng, Jiashi and Kang, Bingyi},
  journal = {arXiv:2501.12375},
  year    = {2025}
}
```
