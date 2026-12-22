"""Create a side-by-side video: source frames next to the coloured depth of each model.

Red means near and blue means far. Each model uses one colour range for the whole clip
(percentiles 2-98 of every tenth frame), so flicker stays visible. The colours are not metres
and must not be compared between models.

Aldy Muardi, 2026. Written with AI assistance.
"""
import argparse
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import matplotlib
import numpy as np

LUT = (matplotlib.colormaps["turbo"](np.arange(256))[:, :3] * 255).round().astype(np.uint8)[:, ::-1]  # BGR
TITLES = {"zipdepth": "ZipDepth", "vda": "VDA Small"}


def colour_range(depth):
    """Percentiles 2 and 98 of every tenth frame."""
    return tuple(float(x) for x in np.percentile(depth[::10].astype(np.float32), (2, 98)))


def colourise(depth, limits, size):
    """Convert one depth map to a BGR image. A large value is near and becomes red."""
    lo, hi = limits
    d = cv2.resize(depth.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    return LUT[(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)]


def put_title(image, text):
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
    cv2.rectangle(image, (0, 0), (width + 20, 40), (0, 0, 0), -1)
    cv2.putText(image, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def comparison_video(clip, depth_files, out, title="Video", width=640):
    """Write the video and return the colour range of each model. `depth_files` maps model name to .npy file."""
    depth = {m: np.load(f, mmap_mode="r") for m, f in depth_files.items()}
    limits = {m: colour_range(d) for m, d in depth.items()}
    cap = cv2.VideoCapture(str(clip))
    fps = Fraction(cap.get(cv2.CAP_PROP_FPS)).limit_denominator(1001)  # keeps 30000/1001
    height = int(round(width * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / cap.get(cv2.CAP_PROP_FRAME_WIDTH) / 2)) * 2
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{width * (1 + len(depth))}x{height}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    for i in range(min(len(d) for d in depth.values())):
        ok, frame = cap.read()
        if not ok:
            break
        parts = [put_title(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA), title)]
        parts += [put_title(colourise(d[i], limits[m], (width, height)), TITLES.get(m, m)) for m, d in depth.items()]
        encoder.stdin.write(np.hstack(parts).tobytes())
    cap.release()
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("Video encoding failed.")
    return limits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--zipdepth", help="Depth file written by depth_runner.py")
    p.add_argument("--vda", help="Depth file written by depth_runner.py")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    files = {m: Path(f) for m, f in (("zipdepth", a.zipdepth), ("vda", a.vda)) if f}
    if not files:
        p.error("Give at least one depth file.")
    comparison_video(a.video, files, a.out)
