#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug  3 17:00:26 2026

Batched HDF5 -> foundation-model feature extraction.

Reads image patches directly from the per-case HDF5 files written by
patching_utils_OTSU_COMET_HDF5.save_case_patches_as_hdf5():

    <hdf5_root>/<case_ID>_patches_hdf5/<case_ID>.h5
        images        (N, H, W, 3) uint8   NHWC
        coords        (N, 2)       int64   (y, x), level-0; -1 = unknown
        source_names  (N,)         utf-8

and writes one feature file per model:

    <output_root>/<case_ID>_features/
        <case_ID>_UNI2.hdf5
        <case_ID>_Virchow2.hdf5
        <case_ID>_GigaPath.hdf5
        <case_ID>_H0mini.hdf5
        <case_ID>_CONCHZ.hdf5
        <case_ID>_Phikonv2.hdf5

Each feature file contains
        features       (N, D)  float32
        coords         (N, 2)  int64   (y, x)  copied from the patch HDF5
        source_names   (N,)    utf-8          copied from the patch HDF5
        patch_index    (N,)    int64   row index into the patch HDF5 'images'
  CONCH-Z only (optional):
        features_unprojected (N, 768) float32  raw CONCH v1.5 vision features
plus attributes describing the model, embedding recipe and source file.

Patch size: set patch_size (CLI --patch_size) to 224 or 256 to match how the
patches were extracted. Stored patches of a different size are resized to it,
and the sizes are recorded in each output file's attributes.

Memory: patches are never loaded all at once. A DataLoader reads one
contiguous slice (one batch) per step from HDF5, and each feature batch is
written straight into a pre-sized HDF5 dataset. Peak RAM is roughly
num_workers * prefetch_factor * batch_size patches.

Models are loaded one at a time (outer loop over models, inner loop over
cases), so each model is loaded once and freed before the next.

Authentication: set the HF_TOKEN environment variable (or run
`huggingface-cli login` once). Do NOT hard-code tokens in source files.
UNI2, Virchow2, GigaPath, H0-mini and CONCH-Z are gated on Hugging Face; request access to each first.

@author: malom

"""

import os
import gc
import glob
import json
import time
import argparse
import traceback
from datetime import datetime

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# =============================================================================
# Device / resource helpers (same logic as the reference EBFE scripts)
# =============================================================================
def get_device_and_gpus():
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        print(f"CUDA available: {n} GPU(s) detected")
        return torch.device("cuda"), n
    print("CUDA not available - using CPU")
    return torch.device("cpu"), 0


def get_optimal_num_workers(num_gpus):
    total = os.cpu_count() or 2
    workers = min(8 * max(num_gpus, 1), total - 2)
    return max(0 if total <= 2 else 2, workers)


def hf_login_from_env():
    """Log in to the HF hub only if a token is provided via environment."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token)
        print("Logged in to Hugging Face hub with HF_TOKEN.")
    else:
        print("HF_TOKEN not set; relying on cached `huggingface-cli login` credentials.")


def normalize_patch_size(patch_size):
    """Accept 224, 256, '256', or (width, height); return (W, H) or None."""
    if patch_size is None:
        return None
    if isinstance(patch_size, (int, np.integer, str)):
        s = int(patch_size)
        size = (s, s)
    else:
        size = tuple(int(v) for v in patch_size)
        if len(size) != 2:
            raise ValueError(f"patch_size must be an int or (width, height); got {patch_size}")
    if min(size) < 1:
        raise ValueError(f"patch_size must be positive; got {patch_size}")
    return size


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# Model registry
#
# Each loader returns (model, transform, embed_fn, info):
#   transform : PIL.Image -> FloatTensor (3, h, w)
#   embed_fn  : (model, batch_tensor) -> dict of name -> (B, D) tensor.
#               The key "features" is mandatory; others are optional extras.
#   info      : dict of attributes saved into the output HDF5.
# =============================================================================
def load_uni2(cfg):
    """UNI2-h, as in EBFE_UNI2_Parallel_1_to_618_OTSU_demo.py.

    timm model with num_classes=0 -> forward() returns the pooled CLS token,
    shape (B, 1536).
    """
    import timm
    from huggingface_hub import hf_hub_download

    local_dir = cfg.get("uni2_ckpt_dir", "../assets/ckpts/uni2-h/")
    os.makedirs(local_dir, exist_ok=True)
    # No force_download: reuse the cached checkpoint on subsequent runs.
    ckpt = hf_hub_download("MahmoodLab/UNI2-h", filename="pytorch_model.bin",
                           local_dir=local_dir)
    timm_kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    model = timm.create_model(pretrained=False, **timm_kwargs)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def embed(m, x):
        return {"features": m(x)}  # (B, 1536)

    info = {"model_id": "MahmoodLab/UNI2-h",
            "embedding": "pooled CLS token (timm num_classes=0)",
            "expected_dim": 1536}
    return model, transform, embed, info


def load_virchow2(cfg):
    """Virchow2, as in EBFE_Virchow2_Parallel_1_to_618_OTSU_demo.py.

    Output tokens: [CLS, 4 register tokens, 256 patch tokens].
    Embedding = concat(CLS, mean(patch tokens)) -> (B, 2560).
    """
    import timm
    from timm.layers import SwiGLUPacked

    model = timm.create_model("hf-hub:paige-ai/Virchow2", pretrained=True,
                              mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
    n_prefix = int(getattr(model, "num_prefix_tokens", 5))  # 1 CLS + 4 reg = 5

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def embed(m, x):
        tokens = m(x)                                  # (B, 261, 1280)
        cls = tokens[:, 0]
        patch_mean = tokens[:, n_prefix:].mean(dim=1)
        return {"features": torch.cat([cls, patch_mean], dim=-1)}  # (B, 2560)

    info = {"model_id": "paige-ai/Virchow2",
            "embedding": f"concat(CLS, mean(patch tokens[{n_prefix}:]))",
            "expected_dim": 2560}
    return model, transform, embed, info


def load_gigapath(cfg):
    """Prov-GigaPath tile encoder, as in EBFE_ProvGigaPath_..._demo.py.

    NOTE: the timm prov-gigapath model already returns a pooled (B, 1536)
    vector. The reference script indexed [:, 0] and [:, 5:] on that 2-D output,
    which slices feature *dimensions*, not tokens, and it overwrote the result
    every batch. Here the pooled output is used directly.
    """
    import timm

    model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)

    transform = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    def embed(m, x):
        out = m(x)
        if out.dim() == 3:          # safety: if a version ever returns tokens
            out = out[:, 0]
        return {"features": out}    # (B, 1536)

    info = {"model_id": "prov-gigapath/prov-gigapath",
            "embedding": "pooled tile embedding (timm head)",
            "expected_dim": 1536}
    return model, transform, embed, info


def load_h0mini(cfg):
    """Bioptimus H0-mini (model-card recipe).

    Output tokens (B, 261, 768). Embedding = concat(CLS, mean(patch tokens))
    -> (B, 1536). The CLS token alone is also saved as 'features_cls'.
    """
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    model = timm.create_model("hf-hub:bioptimus/H0-mini", pretrained=True,
                              mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU)
    n_prefix = int(model.num_prefix_tokens)
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))

    def embed(m, x):
        tokens = m(x)                                  # (B, 261, 768)
        cls = tokens[:, 0]
        patch_mean = tokens[:, n_prefix:].mean(dim=1)
        return {"features": torch.cat([cls, patch_mean], dim=-1),  # (B, 1536)
                "features_cls": cls}                                 # (B, 768)

    info = {"model_id": "bioptimus/H0-mini",
            "embedding": f"concat(CLS, mean(patch tokens[{n_prefix}:]))",
            "expected_dim": 1536}
    return model, transform, embed, info


def load_conchz(cfg):
    """MahmoodLab CONCH-Z (CONCH v1.5 vision tower + projection).

    model.eval_transform resizes to 448x448. 'features' = encode_image output
    (projected into the shared image-text space and L2-normalised, 768-d),
    which is what you need for zero-shot / text comparison.
    If cfg['conch_save_unprojected'] is True, the raw CONCH v1.5 vision
    features (identical to Trident's conch_v15) are also saved as
    'features_unprojected'; these are usually the better choice for training
    MIL / linear heads.
    """
    from transformers import AutoModel

    model = AutoModel.from_pretrained("MahmoodLab/CONCH-Z", trust_remote_code=True)
    base_tf = model.eval_transform
    save_unproj = bool(cfg.get("conch_save_unprojected", True))

    def transform(img):
        return base_tf(img)                            # (3, 448, 448)

    def embed(m, x):
        if save_unproj:
            raw = m.encode_image_features(x)           # (B, 768) unprojected
            proj = m.project_image_features(raw)       # (B, 768) projected + L2
            return {"features": proj, "features_unprojected": raw}
        return {"features": m.encode_image(x)}         # (B, 768) projected + L2

    info = {"model_id": "MahmoodLab/CONCH-Z",
            "embedding": "encode_image: projected (proj_contrast) + L2-normalised",
            "expected_dim": 768}
    return model, transform, embed, info


def load_phikonv2(cfg):
    """Owkin Phikon-v2 (model-card recipe).

    Preprocessing uses the model's own AutoImageProcessor (one patch at a time,
    inside the DataLoader workers). Embedding = CLS token of
    last_hidden_state -> (B, 1024).
    """
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
    model = AutoModel.from_pretrained("owkin/phikon-v2")

    def transform(img):
        return processor(img, return_tensors="pt")["pixel_values"][0]  # (3, 224, 224)

    def embed(m, x):
        out = m(pixel_values=x)
        return {"features": out.last_hidden_state[:, 0, :]}           # (B, 1024)

    info = {"model_id": "owkin/phikon-v2",
            "embedding": "CLS token of last_hidden_state",
            "expected_dim": 1024}
    return model, transform, embed, info


MODEL_REGISTRY = {
    # name used in output filename : (loader, default batch size)
    "UNI2":     (load_uni2,     1024),
    "Virchow2": (load_virchow2, 1024),
    "GigaPath": (load_gigapath, 1024),
    "H0mini":   (load_h0mini,   1024),
    "CONCHZ":   (load_conchz,   1024),   # 448x448 input -> smaller batches
    "Phikonv2": (load_phikonv2, 1024),
}


class EmbeddingWrapper(nn.Module):
    """Puts the model-specific embedding recipe inside forward(), so the same
    code path works for plain models, DataParallel and HF custom models whose
    useful entry point is a method (e.g. CONCH-Z encode_image)."""

    def __init__(self, model, embed_fn):
        super().__init__()
        self.model = model
        self.embed_fn = embed_fn

    def forward(self, x):
        return self.embed_fn(self.model, x)


# =============================================================================
# HDF5 patch reading
# =============================================================================
class H5BatchDataset(Dataset):
    """Each item is one *batch*: a contiguous slice images[start:end].

    Contiguous slice reads are far faster than per-row random access on a
    chunked/compressed HDF5 dataset. The file is opened lazily inside each
    DataLoader worker (h5py handles must not be shared across fork).
    """

    def __init__(self, h5_path, transform, batch_size, patch_size=None,
                 image_key="images"):
        self.h5_path = h5_path
        self.transform = transform
        self.batch_size = int(batch_size)
        self.image_key = image_key
        self._h5 = None
        with h5py.File(h5_path, "r") as f:
            shape = f[image_key].shape                  # (N, H, W, 3)
            self.n = int(shape[0])
            self.stored_size = (int(shape[2]), int(shape[1]))   # (W, H)

        # patch_size: what each patch should be before the model transform.
        # None -> use the stored size as-is.
        self.patch_size = normalize_patch_size(patch_size) or self.stored_size
        self.needs_resize = self.patch_size != self.stored_size
        if self.needs_resize:
            print(f"  [WARNING] {os.path.basename(h5_path)}: stored patches are "
                  f"{self.stored_size[0]}x{self.stored_size[1]}, patch_size is "
                  f"{self.patch_size[0]}x{self.patch_size[1]}; resizing on the fly.")

    def __len__(self):
        return (self.n + self.batch_size - 1) // self.batch_size

    def _images(self):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5[self.image_key]

    def __getitem__(self, b):
        start = b * self.batch_size
        end = min(start + self.batch_size, self.n)
        arr = self._images()[start:end]                     # (b, H, W, 3) uint8
        tensors = []
        for a in arr:
            img = Image.fromarray(a).convert("RGB")
            if self.needs_resize:
                img = img.resize(self.patch_size, Image.Resampling.BICUBIC)
            tensors.append(self.transform(img))
        return torch.stack(tensors, 0), start

    def __del__(self):
        try:
            if self._h5 is not None:
                self._h5.close()
        except Exception:
            pass


def find_patch_h5_files(hdf5_root):
    """Return {case_id: h5_path}.

    Accepts a single .h5/.hdf5 file, or a root directory laid out as
    <root>/<case_ID>_patches_hdf5/<case_ID>.h5 (any *.h5 found recursively
    is accepted; the case ID is taken from the file's 'case_id' attribute,
    falling back to the file name).
    """
    if os.path.isfile(hdf5_root):
        paths = [hdf5_root]
    else:
        paths = sorted(set(
            glob.glob(os.path.join(hdf5_root, "**", "*.h5"), recursive=True)
            + glob.glob(os.path.join(hdf5_root, "**", "*.hdf5"), recursive=True)
        ))

    cases = {}
    for p in paths:
        try:
            with h5py.File(p, "r") as f:
                if "images" not in f:
                    continue                     # skip non-patch files (e.g. feature files)
                case_id = f.attrs.get("case_id", None)
            if isinstance(case_id, bytes):
                case_id = case_id.decode()
            case_id = str(case_id) if case_id else os.path.splitext(os.path.basename(p))[0]
            if case_id in cases:
                print(f"[WARNING] duplicate case_id {case_id}: {p} (keeping {cases[case_id]})")
                continue
            cases[case_id] = p
        except Exception as exc:
            print(f"[WARNING] could not open {p}: {exc}")
    return cases


# =============================================================================
# Feature file writing
# =============================================================================
def _copy_in_chunks(src_ds, dst_ds, chunk=65536):
    n = src_ds.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dst_ds[s:e] = src_ds[s:e]


def feature_file_is_complete(path, expected_n):
    if not os.path.isfile(path):
        return False
    try:
        with h5py.File(path, "r") as f:
            return (bool(f.attrs.get("complete", False))
                    and "features" in f
                    and f["features"].shape[0] == expected_n)
    except Exception:
        return False


@torch.no_grad()
def extract_case_features(
    h5_path,
    out_path,
    case_id,
    model_name,
    wrapper,
    transform,
    info,
    device,
    batch_size,
    num_workers,
    use_amp,
    patch_size=None,
):
    """Stream one case through one model and write <out_path>.

    Writes to <out_path>.partial first and renames on success, so an
    interrupted run never leaves a half-written file that looks finished.
    """
    dataset = H5BatchDataset(h5_path, transform, batch_size, patch_size=patch_size)
    n = dataset.n
    if n == 0:
        print(f"  [{model_name}] {case_id}: 0 patches, skipping.")
        return {"status": "empty", "num_patches": 0, "feature_dim": 0}

    loader = DataLoader(
        dataset,
        batch_size=None,              # each item is already a batch
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    tmp_path = out_path + ".partial"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    str_dt = h5py.string_dtype(encoding="utf-8")
    amp_ctx_kwargs = dict(device_type="cuda", dtype=torch.float16,
                          enabled=(use_amp and device.type == "cuda"))
    t0 = time.time()
    written = 0
    datasets = {}

    with h5py.File(h5_path, "r") as src, h5py.File(tmp_path, "w") as dst:
        # ---- spatial metadata (copied in chunks, never fully in RAM) ----
        coords_ds = dst.create_dataset("coords", shape=(n, 2), dtype=np.int64)
        if "coords" in src:
            _copy_in_chunks(src["coords"], coords_ds)
        else:
            coords_ds[...] = -1
        names_ds = dst.create_dataset("source_names", shape=(n,), dtype=str_dt)
        if "source_names" in src:
            _copy_in_chunks(src["source_names"], names_ds)
        dst.create_dataset("patch_index", data=np.arange(n, dtype=np.int64))

        # ---- feature batches ----
        for x, start in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(**amp_ctx_kwargs):
                outs = wrapper(x)

            for key, t in outs.items():
                t = t.float().cpu().numpy()
                if t.ndim != 2 or t.shape[0] != x.shape[0]:
                    raise RuntimeError(
                        f"{model_name}: output '{key}' has shape {t.shape}; "
                        f"expected ({x.shape[0]}, D)")
                if key not in datasets:          # create lazily once D is known
                    d = t.shape[1]
                    datasets[key] = dst.create_dataset(
                        key, shape=(n, d), dtype=np.float32,
                        chunks=(min(n, 1024), d))
                datasets[key][start:start + t.shape[0]] = t

            written += x.shape[0]
            if (start // batch_size) % 10 == 0 or written == n:
                rate = written / max(time.time() - t0, 1e-6)
                print(f"  [{model_name}] {case_id}: {written}/{n} patches "
                      f"({rate:.1f} patches/s)")

        if written != n:
            raise RuntimeError(f"wrote {written} of {n} patches")

        feat_dim = int(datasets["features"].shape[1])
        exp = info.get("expected_dim")
        if exp and feat_dim != exp:
            print(f"  [WARNING] {model_name} feature dim {feat_dim} != expected {exp}")

        # ---- attributes ----
        a = dst.attrs
        a["case_id"] = case_id
        a["model_name"] = model_name
        a["model_id"] = info.get("model_id", "")
        a["embedding"] = info.get("embedding", "")
        a["feature_dim"] = feat_dim
        a["num_patches"] = n
        a["source_patch_h5"] = os.path.abspath(h5_path)
        a["coordinate_order"] = "(y, x) at WSI level 0; -1 indicates unknown"
        a["transform"] = repr(transform)
        a["amp_fp16"] = bool(amp_ctx_kwargs["enabled"])
        a["created"] = datetime.now().isoformat(timespec="seconds")
        for k in ("patch_width", "patch_height", "source_type", "source_wsi_files"):
            if k in src.attrs:
                a[k] = src.attrs[k]
        a["stored_patch_size"] = list(dataset.stored_size)   # (W, H) in the patch HDF5
        a["patch_size"] = list(dataset.patch_size)           # (W, H) fed to the transform
        a["patch_resized"] = bool(dataset.needs_resize)
        a["complete"] = True

    os.replace(tmp_path, out_path)
    secs = time.time() - t0
    print(f"  [{model_name}] {case_id}: saved {n} x {feat_dim} -> {out_path} ({secs:.1f}s)")
    return {"status": "completed", "num_patches": n, "feature_dim": feat_dim,
            "seconds": round(secs, 1)}


# =============================================================================
# Main driver
# =============================================================================
def run_feature_extraction(
    hdf5_root,
    output_root,
    models=("UNI2", "Virchow2", "GigaPath", "H0mini", "CONCHZ", "Phikonv2"),
    batch_size=None,
    num_workers=None,
    use_amp=True,
    overwrite=False,
    model_cfg=None,
    patch_size=224,
):
    """
    Parameters
    ----------
    hdf5_root : str
        Folder produced by save_case_patches_as_hdf5 (e.g. 'test_wsi_hdf5/'),
        or a single patch .h5 file.
    output_root : str
        Where <case_ID>_features/ folders are created.
    patch_size : int, (width, height) or None
        Patch size the HDF5 files were extracted at, e.g. 224 or 256. It
        should match the patch_size used in save_case_patches_as_hdf5.
        If a file's stored patches differ, they are resized to this size
        (with a warning). None = use whatever size is stored. Each model's
        transform then maps the patch to that model's native input
        (224 for UNI2/Virchow2/GigaPath/H0-mini/Phikon-v2, 448 for CONCH-Z).
    models : iterable of str
        Any subset of MODEL_REGISTRY keys.
    batch_size : int or None
        Override for every model; None uses each model's default.
    num_workers : int or None
        DataLoader workers; None picks automatically.
    use_amp : bool
        fp16 autocast on CUDA (as in the reference scripts / H0-mini card).
    overwrite : bool
        Re-extract even when a complete feature file already exists.
    model_cfg : dict
        Extra options, e.g. {'uni2_ckpt_dir': ..., 'conch_save_unprojected': True}.

    Returns
    -------
    pandas.DataFrame with one row per (case, model).
    """
    model_cfg = dict(model_cfg or {})
    patch_size = normalize_patch_size(patch_size)
    print(f"Patch size: {'as stored' if patch_size is None else f'{patch_size[0]}x{patch_size[1]}'}")
    unknown = [m for m in models if m not in MODEL_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}; choose from {list(MODEL_REGISTRY)}")

    os.makedirs(output_root, exist_ok=True)
    cases = find_patch_h5_files(hdf5_root)
    if not cases:
        raise FileNotFoundError(f"No patch HDF5 files (with an 'images' dataset) under {hdf5_root}")
    print(f"Found {len(cases)} case(s): {', '.join(list(cases)[:10])}"
          f"{' ...' if len(cases) > 10 else ''}")

    device, num_gpus = get_device_and_gpus()
    if num_workers is None:
        num_workers = get_optimal_num_workers(num_gpus)
    print(f"Using num_workers = {num_workers}")
    hf_login_from_env()

    def out_path_for(case_id, model_name):
        d = os.path.join(output_root, f"{case_id}_features")
        return os.path.join(d, f"{case_id}_{model_name}.hdf5")

    def n_patches(p):
        with h5py.File(p, "r") as f:
            return int(f["images"].shape[0])

    results = []
    for model_name in models:
        loader_fn, default_bs = MODEL_REGISTRY[model_name]
        bs = int(batch_size or default_bs)

        # Skip loading the model entirely if every case is already done or empty.
        todo = {}
        for c, p in cases.items():
            n = n_patches(p)
            if n == 0:
                print(f"[{model_name}] {c}: 0 patches in {p}, skipping.")
                results.append({"case_id": c, "model": model_name, "status": "empty",
                                "num_patches": 0, "hdf5_path": "", "error": ""})
            elif overwrite or not feature_file_is_complete(out_path_for(c, model_name), n):
                todo[c] = p
            else:
                print(f"[{model_name}] {c}: complete file exists, skipping.")
                results.append({"case_id": c, "model": model_name, "status": "skipped_existing",
                                "hdf5_path": out_path_for(c, model_name), "error": ""})
        if not todo:
            continue

        print(f"\n{'=' * 70}\nLoading {model_name} (batch_size={bs})")
        try:
            model, transform, embed_fn, info = loader_fn(model_cfg)
        except Exception as exc:
            print(f"[ERROR] could not load {model_name}: {exc}")
            traceback.print_exc()
            for c in todo:
                results.append({"case_id": c, "model": model_name, "status": "model_load_error",
                                "hdf5_path": "", "error": str(exc)})
            continue

        wrapper = EmbeddingWrapper(model, embed_fn).eval().to(device)
        if num_gpus > 1:
            wrapper = nn.DataParallel(wrapper)
            print(f"{model_name} wrapped with DataParallel over {num_gpus} GPUs")

        for case_id, h5_path in todo.items():
            out_path = out_path_for(case_id, model_name)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            print(f"\n[{model_name}] case {case_id}  <-  {h5_path}")
            try:
                r = extract_case_features(
                    h5_path=h5_path, out_path=out_path, case_id=case_id,
                    model_name=model_name, wrapper=wrapper, transform=transform,
                    info=info, device=device, batch_size=bs,
                    num_workers=num_workers, use_amp=use_amp,
                    patch_size=patch_size,
                )
                results.append({"case_id": case_id, "model": model_name,
                                "hdf5_path": out_path if r["status"] == "completed" else "",
                                "error": "", **r})
            except Exception as exc:
                print(f"[ERROR] {model_name} / {case_id}: {exc}")
                traceback.print_exc()
                if os.path.exists(out_path + ".partial"):
                    os.remove(out_path + ".partial")
                results.append({"case_id": case_id, "model": model_name, "status": "error",
                                "hdf5_path": "", "error": str(exc)})
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        # Free GPU memory before loading the next model.
        del wrapper, model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    summary_csv = os.path.join(output_root, "feature_extraction_summary.csv")
    if os.path.exists(summary_csv) and not df.empty:
        # keep history across runs; latest entry per (case, model) wins
        old = pd.read_csv(summary_csv)
        df = (pd.concat([old, df], ignore_index=True)
                .drop_duplicates(subset=["case_id", "model"], keep="last"))
    df.to_csv(summary_csv, index=False)
    print(f"\nSummary saved to {summary_csv}")
    if not df.empty:
        print(df.groupby(["model", "status"]).size().to_string())
    return df


# =============================================================================
# Downstream helpers
# =============================================================================
def load_features(feature_h5, keys=("features", "coords", "source_names"), rows=None):
    """Load (part of) a feature file, e.g. for a classifier or spatial plot.

    rows: optional slice/array of row indices to avoid loading everything.
    Returns a dict of numpy arrays plus 'attrs'.
    """
    out = {}
    with h5py.File(feature_h5, "r") as f:
        sel = slice(None) if rows is None else rows
        for k in keys:
            if k in f:
                v = f[k][sel]
                if k == "source_names":
                    v = np.array([s.decode() if isinstance(s, bytes) else s for s in v])
                out[k] = v
        out["attrs"] = dict(f.attrs)
    return out


def iter_feature_batches(feature_h5, batch_size=8192, key="features"):
    """Stream (features, coords, source_names) in batches without loading all."""
    with h5py.File(feature_h5, "r") as f:
        n = f[key].shape[0]
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            yield (f[key][s:e], f["coords"][s:e],
                   f["source_names"][s:e].astype(str))


# =============================================================================
# CLI
# =============================================================================
def parse_args():
    
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hdf5_root", default="/path_to_patches_HDF5/",
                   help="Folder of <case>_patches_hdf5/<case>.h5, or one .h5 file")
    p.add_argument("--output_root", default="/Path_to_patches_HDF5_FMs_features/",
                   help="Where <case>_features/ folders are written")
    p.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY),
                   choices=list(MODEL_REGISTRY))
    p.add_argument("--patch_size", type=int, default=224,
                   help="Patch size used at extraction, e.g. 224 or 256 (0 = use stored size)")
    
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override batch size for all models (default: per-model)")
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--no_amp", action="store_true", help="Disable fp16 autocast")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--uni2_ckpt_dir", default="../assets/ckpts/uni2-h/")
    p.add_argument("--conch_projected_only", action="store_true",
                   help="CONCH-Z: save only projected features (skip features_unprojected)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_feature_extraction(
        hdf5_root=args.hdf5_root,
        output_root=args.output_root,
        models=args.models,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        overwrite=args.overwrite,
        patch_size=args.patch_size or None,
        model_cfg={
            "uni2_ckpt_dir": args.uni2_ckpt_dir,
            "conch_save_unprojected": not args.conch_projected_only,
        },
    )
