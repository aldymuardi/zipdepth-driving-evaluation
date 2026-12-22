"""Cut the test clips from the original Pexels videos.

The clips are not included in this repository. Download the four videos listed in data/clips.csv
from Pexels at the original resolution, keep their file names, and place them in one folder.

    python src/prepare_clips.py --source DOWNLOADS --out clips

Aldy Muardi, 2026. Written with AI assistance.
"""
import argparse
import csv
import subprocess
from pathlib import Path

from setup_models import sha256

TABLE = Path(__file__).resolve().parents[1] / "data" / "clips.csv"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="Folder with the videos downloaded from Pexels")
    p.add_argument("--out", required=True, help="Folder for the finished clips")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(TABLE, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        source, clip = Path(a.source) / r["source_file"], Path(a.out) / f"{r['clip']}.mp4"
        if not source.exists():
            print(f"[MISSING] {r['source_file']}: download it from {r['page_url']}")
            continue
        if sha256(source) != r["source_sha256"]:
            print(f"[NOTE] {source.name} differs from the file used in the evaluation. Results may differ slightly.")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", r["start_s"], "-i", str(source), "-frames:v", r["frames"],
                        "-vf", "scale=1920:1080:flags=lanczos", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                        "-pix_fmt", "yuv420p", str(clip)], check=True)
        print(f"[OK] {clip.name}: {r['frames']} frames")


if __name__ == "__main__":
    main()
