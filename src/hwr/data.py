"""IAM word images: parse words.txt, split as the Keras example does (or by page), and cache 32 x 128 images."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import ROOT, load_config


def read_lines(cfg: dict) -> list[str]:
    """Lines of words.txt with segmentation status "ok", in file order (the example's words_list)."""
    keep = cfg["data"]["keep_status"]
    out = []
    for line in (ROOT / cfg["data"]["words_file"]).read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith("#"):
            continue
        if line.split(" ")[1] == keep:
            out.append(line)
    return out


def image_path(word_id: str, cfg: dict):
    a, b = word_id.split("-")[:2]
    return ROOT / cfg["data"]["image_dir"] / a / f"{a}-{b}" / f"{word_id}.png"


def random_split(lines: list[str], scfg: dict) -> dict[str, list[str]]:
    """The example's split: np.random.seed(42); np.random.shuffle(words_list); 90 / 5 / 5."""
    lines = list(lines)
    np.random.seed(scfg["seed"])
    np.random.shuffle(lines)
    i = int(scfg["train"] * len(lines))
    train, rest = lines[:i], lines[i:]
    j = int(0.5 * len(rest))
    return {"train": train, "validation": rest[:j], "test": rest[j:]}


def form_split(lines: list[str], scfg: dict) -> dict[str, list[str]]:
    """Whole handwritten pages (IAM forms) go to one split, so no page is in train and test."""
    forms = sorted({"-".join(l.split(" ")[0].split("-")[:2]) for l in lines})
    rng = np.random.default_rng(scfg["seed"])
    rng.shuffle(forms)
    n_tr = int(scfg["train"] * len(forms))
    n_va = int(scfg["validation"] * len(forms))
    where = {f: "train" for f in forms[:n_tr]} | {f: "validation" for f in forms[n_tr:n_tr + n_va]} \
        | {f: "test" for f in forms[n_tr + n_va:]}
    out = {"train": [], "validation": [], "test": []}
    for l in lines:
        out[where["-".join(l.split(" ")[0].split("-")[:2])]].append(l)
    return out


def word_id(line: str) -> str:
    return line.split(" ")[0]


def label(line: str) -> str:
    return line.strip().split(" ")[-1]


def resize_pad(img: Image.Image, width: int, height: int) -> np.ndarray:
    """The example's distortion_free_resize: fit inside height x width keeping the aspect ratio, then pad with zeros,
    the extra pixel going to the top and the left. Returns float32 in [0, 1], shape (height, width)."""
    w0, h0 = img.size
    s = min(width / w0, height / h0)
    w1, h1 = max(1, round(w0 * s)), max(1, round(h0 * s))
    a = np.asarray(img.resize((w1, h1), Image.BILINEAR), dtype=np.float32) / 255.0
    ph, pw = height - h1, width - w1
    top, left = ph // 2 + ph % 2, pw // 2 + pw % 2
    out = np.zeros((height, width), dtype=np.float32)
    out[top:top + h1, left:left + w1] = a
    return out


def build_cache(cfg: dict | None = None) -> dict:
    """Read every "ok" image once. Images that are empty files or cannot be decoded are recorded and skipped, as the
    example skips empty files."""
    cfg = cfg or load_config()
    lines = read_lines(cfg)
    h, w = cfg["data"]["height"], cfg["data"]["width"]
    imgs, ids, bad = [], [], []
    for l in lines:
        wid = word_id(l)
        p = image_path(wid, cfg)
        try:
            if p.stat().st_size == 0:
                raise OSError("empty")
            with Image.open(p) as im:
                imgs.append((resize_pad(im.convert("L"), w, h) * 255).round().astype(np.uint8))
            ids.append(wid)
        except OSError:
            bad.append(wid)
    out = ROOT / cfg["data"]["cache"]
    np.savez_compressed(out, images=np.stack(imgs), ids=np.array(ids), bad=np.array(bad))
    return {"n_images": len(ids), "n_unreadable": len(bad), "unreadable": bad}


def load_cache(cfg: dict):
    z = np.load(ROOT / cfg["data"]["cache"])
    return z["images"], list(z["ids"]), list(z["bad"])


def download(cfg: dict | None = None) -> None:
    """The example's download steps: fetch IAM_Words.zip into data/raw, untar words.tgz into data/words, copy
    words.txt to data/."""
    import shutil
    import tarfile
    import urllib.request
    import zipfile

    cfg = cfg or load_config()
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / "IAM_Words.zip"
    if not zpath.exists():
        urllib.request.urlretrieve(cfg["data"]["url"], zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw)
    (ROOT / cfg["data"]["image_dir"]).mkdir(parents=True, exist_ok=True)
    with tarfile.open(raw / "IAM_Words" / "words.tgz") as t:
        t.extractall(ROOT / cfg["data"]["image_dir"], filter="data")
    shutil.copy(raw / "IAM_Words" / "words.txt", ROOT / cfg["data"]["words_file"])


if __name__ == "__main__":
    c = load_config()
    if not (ROOT / c["data"]["words_file"]).exists():
        download(c)
    print(build_cache(c) | {"unreadable": "see results.json"})
