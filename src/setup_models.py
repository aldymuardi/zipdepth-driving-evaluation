"""Download ZipDepth and Video Depth Anything Small at fixed versions and verify the weights.

Aldy Muardi, 2026. Written with AI assistance.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

REPOS = {
    "zipdepth": ("https://github.com/fabiotosi92/ZipDepth", "91f3fd21e131641f51e8d35736d1958350180e3a"),
    "vda": ("https://github.com/DepthAnything/Video-Depth-Anything", "4f5ae23172ba60fd7bc11ef671cca678842c7072"),
}
VDA_WEIGHTS_URL = ("https://huggingface.co/depth-anything/Video-Depth-Anything-Small/"
                   "resolve/main/video_depth_anything_vits.pth")
SHA256 = {
    "zipdepth": "a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65",
    "vda": "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def setup_models(root, models=("zipdepth", "vda")):
    """Return two dictionaries: the code folder and the weight file of each model."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "easydict"], check=True)
    code, weights = {}, {}
    for name in models:
        url, commit = REPOS[name]
        code[name] = root / name
        if not code[name].exists():
            subprocess.run(["git", "clone", "--quiet", url, str(code[name])], check=True)
        subprocess.run(["git", "-C", str(code[name]), "checkout", "--quiet", commit], check=True)
        if name == "zipdepth":
            weights[name] = code[name] / "checkpoints" / "zipdepth_base.pth"  # included in the ZipDepth repository
        else:
            weights[name] = root / "video_depth_anything_vits.pth"
            if not weights[name].exists():
                part = str(weights[name]) + ".part"
                urllib.request.urlretrieve(VDA_WEIGHTS_URL, part)
                os.replace(part, weights[name])
        if sha256(weights[name]) != SHA256[name]:
            raise RuntimeError(f"{weights[name]} is not the version used in this evaluation. Delete the file and try again.")
        print(f"[OK] {name}: commit {commit[:8]}, weights verified")
    return code, weights


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="models", help="Folder for the model code and weights")
    p.add_argument("--models", nargs="+", choices=REPOS, default=list(REPOS))
    a = p.parse_args()
    setup_models(a.root, a.models)
