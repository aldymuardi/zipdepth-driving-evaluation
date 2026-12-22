"""Run one depth model on one video or image folder and save raw relative depth.

Both models follow the same path: decode -> resize once to the model input size -> infer -> CPU array.
Decoding and model loading are timed separately and are not part of the pipeline time.
Depth is relative (no metres). It is stored unmodified, at the model's own input resolution.

Aldy Muardi, 2026. Written with AI assistance.
ZipDepth: https://github.com/fabiotosi92/ZipDepth (MIT)
Video Depth Anything Small: https://github.com/DepthAnything/Video-Depth-Anything (Apache-2.0)
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

# Input-size rule of each model: multiple of 32 (ZipDepth) or 14 (ViT patches in VDA).
MODELS = {
    "zipdepth": {"short_side": 384, "multiple": 32, "interp": cv2.INTER_LINEAR},
    "vda": {"short_side": 392, "multiple": 14, "interp": cv2.INTER_CUBIC},
}


def model_size(h, w, short_side, multiple):
    """Return (height, width) with the aspect ratio kept and both sides rounded to `multiple`."""
    scale = short_side / min(h, w)
    return tuple(max(multiple, int(round(v * scale / multiple)) * multiple) for v in (h, w))


def vda_input_size(h, w):
    """Return the `input_size` that makes VDA keep an (h, w) input.

    VDA lowers `input_size` by itself when the aspect ratio is above 1.78. The model code is not changed;
    this only finds the argument whose lowered value equals the short side we already chose.
    """
    short, ratio = min(h, w), max(h, w) / min(h, w)
    if ratio <= 1.78:
        return short
    for size in range(short, 4 * short):
        if round(int(size * 1.777 / ratio) / 14) * 14 == short:
            return size
    raise ValueError(f"No input_size keeps {w}x{h}")


class ImageFolder:
    """Give a sorted folder of PNG frames the same interface as cv2.VideoCapture."""

    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.png"))
        self.i = 0

    def isOpened(self):
        return bool(self.files)

    def read(self):
        if self.i >= len(self.files):
            return False, None
        frame = cv2.imread(str(self.files[self.i]))
        self.i += 1
        return frame is not None, frame

    def release(self):
        pass


def read_resized(path, short_side, multiple, interp, max_frames=None, fps=None):
    """Decode a video or PNG folder and resize each frame once. Only small frames stay in RAM."""
    folder = Path(path).is_dir()
    cap = ImageFolder(path) if folder else cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    if not folder:
        fps = cap.get(cv2.CAP_PROP_FPS)
    frames, t_decode, t_resize, source = [], 0.0, 0.0, None
    while max_frames is None or len(frames) < max_frames:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        if source is None:
            source = frame.shape[:2]
            h, w = model_size(*source, short_side, multiple)
        small = cv2.resize(frame, (w, h), interpolation=interp)
        t2 = time.perf_counter()
        frames.append(small)
        t_decode += t1 - t0
        t_resize += t2 - t1
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames in {path}")
    return np.stack(frames), fps, source, t_decode, t_resize


def run_zipdepth(frames_bgr, args):
    """Each frame is processed on its own; there is no link between frames."""
    sys.path.insert(0, args.repo)
    from zipdepth.inference.predictor import DepthInference
    t0 = time.perf_counter()
    net = DepthInference(args.weights, device=args.device, use_half=args.precision == "fp16",
                         input_size=args.short_side, warmup_iters=0)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(args.warmup):
        net.infer_image(frames_bgr[0])
    t_warm = time.perf_counter() - t0
    reset_peak(args.device)
    out = np.empty(frames_bgr.shape[:3], np.float32)
    t0 = time.perf_counter()
    for i, frame in enumerate(frames_bgr):
        out[i] = net.infer_image(frame)  # returns a CPU array, so the GPU work has finished
    return out, t_load, t_warm, time.perf_counter() - t0


def run_vda(frames_bgr, args):
    """Windows of 32 frames with 10 overlapping frames, then aligned to each other by the model code."""
    sys.path.insert(0, args.repo)
    from video_depth_anything.video_depth import VideoDepthAnything
    t0 = time.perf_counter()
    net = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True), strict=True)
    net = net.to(args.device).eval()
    t_load = time.perf_counter() - t0
    frames_rgb = frames_bgr[..., ::-1].copy()
    size = vda_input_size(*frames_rgb.shape[1:3])
    used = []  # records the tensor size that really enters the model
    forward = net.forward
    net.forward = lambda x: (used.append(tuple(x.shape[-2:])), forward(x))[1]
    infer = lambda x: net.infer_video_depth(x, 1, input_size=size, device=args.device, fp32=args.precision == "fp32")[0]
    t0 = time.perf_counter()
    if args.warmup:
        infer(frames_rgb[:1])  # padded to one full window by the model code
    t_warm = time.perf_counter() - t0
    reset_peak(args.device)
    t0 = time.perf_counter()
    out = infer(frames_rgb)
    if set(used) != {frames_rgb.shape[1:3]}:
        raise RuntimeError(f"VDA changed the input size to {set(used)}")
    return np.asarray(out, np.float32), t_load, t_warm, time.perf_counter() - t0


def reset_peak(device):
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--repo", required=True, help="Folder of the cloned model repository")
    p.add_argument("--weights", required=True)
    p.add_argument("--video", required=True, help="Video file or folder of PNG frames")
    p.add_argument("--out", required=True, help="Output prefix, e.g. output/clip_zipdepth")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--fps", type=float, help="Frame rate of an image folder (KITTI: 10)")
    p.add_argument("--short-side", type=int)
    p.add_argument("--max-frames", type=int)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()
    cfg = MODELS[args.model]
    args.short_side = args.short_side or cfg["short_side"]

    frames, fps, source, t_decode, t_resize = read_resized(
        args.video, args.short_side, cfg["multiple"], cfg["interp"], args.max_frames, args.fps)
    run = run_zipdepth if args.model == "zipdepth" else run_vda
    depth, t_load, t_warm, t_infer = run(frames, args)

    if depth.shape != frames.shape[:3]:
        raise RuntimeError(f"Shape {depth.shape} does not match input {frames.shape[:3]}")
    if not np.isfinite(depth).all():
        raise RuntimeError("Depth contains NaN or infinity")
    half = depth.astype(np.float16)
    if not np.isfinite(half).all():
        raise RuntimeError("Depth does not fit float16")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{out}_depth.npy", half)
    n, t_pipe = len(frames), t_resize + t_infer
    info = {
        "model": args.model, "video": Path(args.video).name, "frames": n, "video_fps": fps,
        "source_hw": list(source), "input_hw": list(frames.shape[1:3]), "precision": args.precision, "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "seconds": {"load_model": t_load, "warmup": t_warm, "decode": t_decode,
                    "resize": t_resize, "infer": t_infer, "pipeline": t_pipe},
        "pipeline_fps": n / t_pipe, "pipeline_ms_per_frame": 1000 * t_pipe / n,
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None,
        "peak_ram_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "torch": torch.__version__, "runner": "1.1",
        "depth_min": float(depth.min()), "depth_max": float(depth.max()), "depth_mean": float(depth.mean()),
        "stored_as": "float16",
    }
    Path(f"{out}_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{args.model}: {n} frames, input {frames.shape[2]}x{frames.shape[1]}, "
          f"{info['pipeline_ms_per_frame']:.1f} ms/frame, {info['pipeline_fps']:.1f} FPS")


if __name__ == "__main__":
    main()
