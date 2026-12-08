"""Official MNIST IDX dataset loader with strict fit / dev / sealed-test split discipline.

Downloads standard MNIST IDX files into `experiments/mnist_nogd/local/data/` using pure
Python stdlib (`urllib.request`, `gzip`, `struct`), verifies magic headers and dimensions,
and guards the official 10,000-image test set behind `allow_sealed=True` so dev iteration
cannot accidentally touch it.
"""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import random
import struct
import urllib.request

try:
    import numpy as _np
except ImportError:
    _np = None

EXP_ROOT = Path(__file__).resolve().parent
DATA_DIR = EXP_ROOT / "local" / "data"

MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
)

MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

MNIST_SHA256 = {
    "train_images": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train_labels": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "test_images": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "test_labels": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}

FIT_SIZE = 50_000
DEV_SIZE = 10_000
TEST_SIZE = 10_000

INPUT_NAMES = tuple(f"px_{r}_{c}" for r in range(28) for c in range(28)) + ("pad_noise",)
PAD_NOISE_INDEX = 784


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_mnist(data_dir=DATA_DIR, verify_sha256=True):
    """Download official MNIST IDX gzip files into `data_dir` if missing and verify SHA-256."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, fname in MNIST_FILES.items():
        dest = data_dir / fname
        expected = MNIST_SHA256[key]
        if not dest.is_file() or dest.stat().st_size == 0:
            last_err = None
            for base in MNIST_MIRRORS:
                url = base + fname
                tmp = dest.with_suffix(".gz.tmp")
                try:
                    urllib.request.urlretrieve(url, tmp)
                    if verify_sha256 and _file_sha256(tmp) != expected:
                        raise ValueError(f"SHA-256 mismatch for downloaded {fname}")
                    tmp.replace(dest)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if tmp.exists():
                        tmp.unlink()
            if last_err is not None:
                raise RuntimeError(f"failed to download {fname}: {last_err}") from last_err
        elif verify_sha256 and _file_sha256(dest) != expected:
            raise ValueError(f"SHA-256 mismatch for cached {dest}; delete the file to re-download")
        paths[key] = dest
    return paths


def _read_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051 or rows != 28 or cols != 28:
            raise ValueError(f"unexpected IDX image header in {path}: {(magic, count, rows, cols)}")
        raw = f.read(count * rows * cols)
        if len(raw) != count * rows * cols:
            raise ValueError(f"truncated IDX image file: {path}")
    return raw, count


def _read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"unexpected IDX label header in {path}: {(magic, count)}")
        raw = f.read(count)
        if len(raw) != count:
            raise ValueError(f"truncated IDX label file: {path}")
    return raw, count


def load_split(split, *, allow_sealed=False, as_numpy=True, data_dir=DATA_DIR):
    """Load `fit` (50k), `dev` (10k), `train_full` (60k), or sealed `test` (10k).

    Returns `(images, labels)` where `images` has shape `(N, 784)` with exact uint8 values
    in `[0, 255]` (as numpy uint8 array if `as_numpy and numpy installed`, else list of tuples).
    """
    if split == "test" and not allow_sealed:
        raise RuntimeError(
            "Official MNIST test set is SEALED during development. "
            "Pass allow_sealed=True only during final compiled evaluation."
        )
    paths = ensure_mnist(data_dir)
    if split in ("fit", "dev", "train_full"):
        raw_img, n_img = _read_idx_images(paths["train_images"])
        raw_lab, n_lab = _read_idx_labels(paths["train_labels"])
        if n_img != 60_000 or n_lab != 60_000:
            raise ValueError(f"expected 60,000 train samples, got {(n_img, n_lab)}")
        if split == "fit":
            start, end = 0, FIT_SIZE
        elif split == "dev":
            start, end = FIT_SIZE, FIT_SIZE + DEV_SIZE
        else:
            start, end = 0, 60_000
    elif split == "test":
        raw_img, n_img = _read_idx_images(paths["test_images"])
        raw_lab, n_lab = _read_idx_labels(paths["test_labels"])
        if n_img != TEST_SIZE or n_lab != TEST_SIZE:
            raise ValueError(f"expected 10,000 test samples, got {(n_img, n_lab)}")
        start, end = 0, TEST_SIZE
    else:
        raise ValueError(f"unknown split: {split!r}")

    if as_numpy and _np is not None:
        imgs = _np.frombuffer(raw_img, dtype=_np.uint8).reshape(-1, 784)[start:end].copy()
        labs = _np.frombuffer(raw_lab, dtype=_np.uint8)[start:end].copy()
        return imgs, labs

    imgs = [
        tuple(float(b) for b in raw_img[i * 784 : (i + 1) * 784])
        for i in range(start, end)
    ]
    labs = [int(raw_lab[i]) for i in range(start, end)]
    return imgs, labs


def to_obs(img_784, pad_noise=0.0):
    """Convert a 784-element image into a 785-element circuit observation `(px..., pad_noise)`."""
    return tuple(float(x) for x in img_784) + (float(pad_noise),)


def shift_image(img_784, dy, dx):
    """Shift a 28x28 flattened image by `(dy, dx)` pixels with zero padding."""
    out = [0.0] * 784
    for r in range(28):
        sr = r - dy
        if not 0 <= sr < 28:
            continue
        for c in range(28):
            sc = c - dx
            if 0 <= sc < 28:
                out[r * 28 + c] = float(img_784[sr * 28 + sc])
    return tuple(out)


def perturb_noisy_image(img_784, rng, *, gauss_sigma=20.0, salt_pepper=0.02):
    """Add integer-quantized Gaussian + salt-and-pepper noise clipped to `[0, 255]`."""
    out = []
    for x in img_784:
        v = float(x)
        if salt_pepper > 0.0:
            u = rng.random()
            if u < salt_pepper * 0.5:
                v = 255.0
            elif u < salt_pepper:
                v = 0.0
            elif gauss_sigma > 0.0:
                v += rng.gauss(0.0, gauss_sigma)
        elif gauss_sigma > 0.0:
            v += rng.gauss(0.0, gauss_sigma)
        iv = max(0, min(255, int(round(v))))
        out.append(float(iv))
    return tuple(out)


def dataset_hashes(data_dir=DATA_DIR):
    """Return SHA-256 digests of the downloaded MNIST IDX gzip files."""
    paths = ensure_mnist(data_dir)
    out = {}
    for k, p in paths.items():
        h = hashlib.sha256()
        h.update(p.read_bytes())
        out[k] = h.hexdigest()
    return out
