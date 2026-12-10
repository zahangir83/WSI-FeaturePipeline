#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Aug  3 18:00:26 2026

Slide-level aggregation of patch features from pathology foundation models.

Input per WSI : HDF5 file  <hdf5_dir>/<sample_id>_features/<sample_id>_<FM>.hdf5   with dataset "features" [N x D]
                e.g. .../PARBGD-0CVOK3 - B2_features/PARBGD-0CVOK3 - B2_CONCHZ.hdf5  (N ~ 45000, D = 768)
                sample_id comes from the 'sample_id' column of data_logs.csv
Output        : <output_dir>/<FM>/<FM>_<METHOD>.npy   [n_cases x dim]  (e.g. CONCHZ/CONCHZ_TITAN.npy)
                <output_dir>/<FM>/<FM>_<METHOD>_case_ids.csv   row i of the .npy = sample_id in row i
                <FM>_case_ids.csv, <FM>_summary.csv, <FM>_skipped.csv, <FM>_run_log.txt

Aggregation methods
  MEAN, MEAN_SD, Sampler (percentiles)                 -> training-free, deterministic
  AP (attention pooling), MADELEINE (gated ABMIL),
  HA_KMeans, HA_Leiden (cluster + hybrid aggregator),
  HETAIROS (2 pre-norm transformer blocks, see Hetairos.png)
                                                       -> LEARNABLE: weights must be trained with a
                                                          classification head (train_hetairos_aggregator)
                                                          before the embeddings are meaningful.
  FEATHER, TITAN, GIGAPATH_SLIDE                       -> PRETRAINED slide encoders (frozen, deterministic):
     FEATHER        : ABMIL pretrained on a 108-class pan-cancer task (24K slides), Shao et al., ICML 2025.
                      Works with UNI (1024-d), UNI2 (1536-d) or CONCH v1.5 (768-d) patch features.
                      Needs MIL-Lab: https://github.com/mahmoodlab/MIL-Lab
     TITAN          : multimodal slide foundation model (Ding et al., Nat. Med. 2025). CONCH v1.5 features
                      (768-d, 512 px at 20x) + patch coordinates. Needs `transformers`.
     GIGAPATH_SLIDE : Prov-GigaPath LongNet slide encoder (Xu et al., Nature 2024). GigaPath tile features
                      (1536-d) + coordinates -> 768-d. Needs the prov-gigapath repo and a CUDA GPU.
     All three are gated on Hugging Face: request access, then `export HF_TOKEN=...` (never hard-code it).

Original author: malom (2025-12-10). Revised version with bug fixes, the Hetairos-style aggregator
and pretrained slide encoders.

@author: malom

"""
import os
import sys
import argparse
import datetime
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# NOTE: never hard-code a Hugging Face token. Feature extraction is not done in this script,
# so no login is needed here. Where it is needed, use:  login(token=os.environ["HF_TOKEN"])


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensor(x, device=DEVICE):
    """[N, D] numpy/tensor -> float32 tensor [1, N, D] on device."""
    t = torch.as_tensor(np.asarray(x, dtype=np.float32)) if not torch.is_tensor(x) else x.float()
    if t.dim() == 2:
        t = t.unsqueeze(0)
    return t.to(device)


# ======================================================================
# 1. Training-free statistics
# ======================================================================
PERCENTILES = [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]


def stats_aggregation(feats):
    """
    feats: [N, D]
    returns dict: MEAN [D], MEAN_SD [2D], Sampler [10*D]
    """
    feats = np.asarray(feats, dtype=np.float32)
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_p = ex.submit(lambda: np.percentile(feats, PERCENTILES, axis=0).ravel())
        f_m = ex.submit(lambda: feats.mean(axis=0))
        f_s = ex.submit(lambda: feats.std(axis=0))
        sampler, mean, std = f_p.result(), f_m.result(), f_s.result()
    return {"MEAN": mean, "MEAN_SD": np.concatenate([mean, std]), "Sampler": sampler}


# ======================================================================
# 2. Attention pooling / ABMIL (MADELEINE)
# ======================================================================
class AttentionPool(nn.Module):
    """Tanh attention pooling. x: [B, N, D] -> [B, D]"""
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x):
        w = torch.softmax(self.attn(x), dim=1)          # [B, N, 1]
        return torch.sum(w * x, dim=1)


class BatchedABMIL(nn.Module):
    """
    Gated attention (adapted from MADELEINE, Jaume et al., ECCV 2024).
    Returns attention weights [B, N, n_heads].
    """
    def __init__(self, input_dim=1024, hidden_dim=256, dropout=False, n_heads=1, activation="softmax"):
        super().__init__()
        self.activation = activation
        a = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        b = [nn.Linear(input_dim, hidden_dim), nn.Sigmoid()]
        if dropout:
            a.append(nn.Dropout(0.25)); b.append(nn.Dropout(0.25))
        self.attention_a, self.attention_b = nn.Sequential(*a), nn.Sequential(*b)
        self.attention_c = nn.Linear(hidden_dim, n_heads)

    def forward(self, x, return_raw_attention=False):
        assert x.dim() == 3, x.shape
        A = self.attention_c(self.attention_a(x) * self.attention_b(x))
        acts = {"softmax": lambda t: F.softmax(t, dim=1), "leaky_relu": F.leaky_relu,
                "relu": F.relu, "sigmoid": torch.sigmoid}
        if self.activation not in acts:
            raise NotImplementedError(f"Activation {self.activation} not implemented.")
        act_A = acts[self.activation](A)
        return (act_A, A) if return_raw_attention else act_A


class ABMILPool(nn.Module):
    """Slide embedding = attention-weighted sum of patches (multi-head -> concatenated)."""
    def __init__(self, dim, hidden_dim=256, n_heads=1):
        super().__init__()
        self.abmil = BatchedABMIL(dim, hidden_dim, n_heads=n_heads)

    def forward(self, x):                                # x: [B, N, D]
        A = self.abmil(x)                                # [B, N, H]
        return torch.einsum("bnh,bnd->bhd", A, x).flatten(1)   # [B, H*D]


# ======================================================================
# 3. Hybrid (transformer + depthwise-conv) aggregator with clustering
# ======================================================================
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        h = self.norm1(x)                                # computed once (was computed 3x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class ConvMixerBlock(nn.Module):
    """Depthwise 1-D conv block. (Previously named 'MambaBlock', but it is not a Mamba/SSM layer.)"""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x):
        y = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ffn(y)


class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(self, x1, x2):
        g = self.gate(torch.cat([x1, x2], dim=-1))
        return g * x1 + (1 - g) * x2


class WSIHybridAggregator(nn.Module):
    def __init__(self, in_dim=1536, embed_dim=512, depth=4, heads=8):
        super().__init__()
        self.proj = nn.Linear(in_dim, embed_dim)
        self.vit_blocks = nn.ModuleList([TransformerBlock(embed_dim, heads) for _ in range(depth)])
        self.conv_blocks = nn.ModuleList([ConvMixerBlock(embed_dim) for _ in range(depth)])
        self.fusion = GatedFusion(embed_dim)
        self.pool = AttentionPool(embed_dim)

    def forward(self, x):                                # [B, N, in_dim] -> [B, embed_dim]
        x = self.proj(x)
        for v, m in zip(self.vit_blocks, self.conv_blocks):
            x = self.fusion(v(x), m(x))
        return self.pool(x)


class ClusterAttentionFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x):                                # x: [K, D] -> [D]
        return torch.sum(torch.softmax(self.attn(x), dim=0) * x, dim=0)


def kmeans_labels(x_np, n_clusters=40, seed=SEED):
    import faiss
    x = np.ascontiguousarray(x_np, dtype=np.float32)    # faiss needs float32, C-contiguous
    N, D = x.shape
    k = max(1, min(n_clusters, N // 39))                 # faiss needs >= 39 points per centroid
    rng = np.random.default_rng(seed)
    train = x[rng.choice(N, min(N, 30000), replace=False)]
    km = faiss.Kmeans(d=D, k=k, niter=20, verbose=False, seed=seed)
    km.train(train)
    return km.index.search(x, 1)[1].ravel()


def leiden_labels(x_np, resolution=1.0, n_neighbors=15, seed=SEED):
    import anndata as ad
    import scanpy as sc                                  # requires leidenalg + igraph
    adata = ad.AnnData(np.asarray(x_np, dtype=np.float32))
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X", random_state=seed)
    sc.tl.leiden(adata, resolution=resolution, random_state=seed)
    return adata.obs["leiden"].astype(int).to_numpy()


@torch.no_grad()
def cluster_hybrid_aggregate(x_np, model, fusion, labels, max_patches_per_cluster=4096, device=DEVICE):
    """Cluster-wise hybrid aggregation followed by attention fusion of cluster embeddings."""
    model.eval().to(device); fusion.eval().to(device)
    rng = np.random.default_rng(SEED)
    embs = []
    for k in np.unique(labels):
        idx = np.where(labels == k)[0]
        if len(idx) > max_patches_per_cluster:          # bound O(n^2) attention memory
            idx = rng.choice(idx, max_patches_per_cluster, replace=False)
        embs.append(model(to_tensor(x_np[idx], device)).squeeze(0))
    return fusion(torch.stack(embs)).cpu().numpy()


# ======================================================================
# 4. NEW: Hetairos-style aggregator (Hetairos.png)
#    Two stacked PRE-NORM blocks:  x -> LayerNorm -> Multi-Head Attention (Q,K,V) -> (+) residual
#    The coloured input arrows are treated as separate token streams (e.g. several magnifications
#    or tissue regions), each tagged with a learned source embedding. A single [N x 1024] matrix
#    is simply one stream.
# ======================================================================
class PreNormMHABlock(nn.Module):
    """One block in Hetairos.png: x + MHA(LN(x)). Optional FFN (not drawn in the figure)."""
    def __init__(self, dim, heads=8, dropout=0.1, use_ffn=False):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mha = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = (nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(4 * dim, dim)) if use_ffn else None)

    def forward(self, x, key_padding_mask=None):
        h = self.norm(x)
        x = x + self.mha(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0]
        if self.ffn is not None:
            x = x + self.ffn(x)
        return x


class HetairosAggregator(nn.Module):
    """
    Patch features [B, N, in_dim] (in_dim = 1024 here) -> slide embedding [B, embed_dim].

    tokens = [CLS] + Linear(in_dim -> embed_dim)(patches) + source embedding
    2 x PreNormMHABlock  ->  final LayerNorm  ->  CLS token = slide embedding
    """
    def __init__(self, in_dim=1024, embed_dim=512, heads=8, depth=2, n_sources=3,
                 dropout=0.1, use_ffn=False, n_classes=None):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.GELU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.source_emb = nn.Embedding(n_sources, embed_dim)
        self.blocks = nn.ModuleList([PreNormMHABlock(embed_dim, heads, dropout, use_ffn)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_classes) if n_classes else None
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def embed(self, x, source_ids=None, key_padding_mask=None):
        """x: [B, N, in_dim]; source_ids: [B, N] ints (stream of each patch); mask: [B, N] True = padding."""
        B, N, _ = x.shape
        t = self.proj(x)
        if source_ids is None:
            source_ids = torch.zeros(B, N, dtype=torch.long, device=x.device)
        t = t + self.source_emb(source_ids)
        t = torch.cat([self.cls_token.expand(B, -1, -1), t], dim=1)
        if key_padding_mask is not None:                 # CLS is never padded
            key_padding_mask = torch.cat(
                [torch.zeros(B, 1, dtype=torch.bool, device=x.device), key_padding_mask], dim=1)
        for blk in self.blocks:
            t = blk(t, key_padding_mask)
        return self.norm(t[:, 0])                        # [B, embed_dim]

    def forward(self, x, source_ids=None, key_padding_mask=None):
        z = self.embed(x, source_ids, key_padding_mask)
        return self.head(z) if self.head is not None else z


def subsample_patches(feats, max_patches, rng):
    if max_patches is not None and feats.shape[0] > max_patches:
        return feats[np.sort(rng.choice(feats.shape[0], max_patches, replace=False))]
    return feats


@torch.no_grad()
def hetairos_slide_aggregation(features, model, max_patches=8000, device=DEVICE, seed=SEED):
    """
    Slide-level aggregation following Hetairos.png.

    features : [N, 1024] array (one stream) or list of arrays [[N1,1024], [N2,1024], ...] (several streams,
               one per coloured input arrow; stream i gets source id i)
    model    : HetairosAggregator (trained, see train_hetairos_aggregator)
    max_patches : random subsample cap per stream, keeps self-attention memory bounded
    returns  : slide embedding, numpy [embed_dim]
    """
    rng = np.random.default_rng(seed)
    streams = features if isinstance(features, (list, tuple)) else [features]
    xs, ids = [], []
    for s, f in enumerate(streams):
        f = subsample_patches(np.asarray(f, dtype=np.float32), max_patches, rng)
        xs.append(f); ids.append(np.full(len(f), s))
    x = to_tensor(np.concatenate(xs), device)                         # [1, N, D]
    sid = torch.as_tensor(np.concatenate(ids), device=device).unsqueeze(0)
    model.eval().to(device)
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, enabled=use_amp):
        z = model.embed(x, sid)
    return z.float().squeeze(0).cpu().numpy()


def train_hetairos_aggregator(feature_list, labels, in_dim=1024, n_classes=None, epochs=30,
                              lr=1e-4, max_patches=4000, device=DEVICE, val=None):
    """
    Minimal training loop (one slide per step, weakly supervised by slide label).
    feature_list: list of [N_i, in_dim] arrays; labels: int array.  val: optional (feature_list, labels).
    Use ONLY the training split of each of the 5 COMET partitions to avoid leakage.
    """
    set_seed()
    n_classes = n_classes or int(np.max(labels)) + 1
    model = HetairosAggregator(in_dim=in_dim, n_classes=n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(SEED)
    for ep in range(epochs):
        model.train(); total = 0.0
        for i in rng.permutation(len(feature_list)):
            x = to_tensor(subsample_patches(feature_list[i], max_patches, rng), device)
            loss = F.cross_entropy(model(x), torch.tensor([labels[i]], device=device))
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item()
        msg = f"epoch {ep + 1}/{epochs}  train loss {total / len(feature_list):.4f}"
        if val is not None:
            model.eval()
            with torch.no_grad():
                pred = [model(to_tensor(subsample_patches(f, max_patches, rng), device)).argmax(1).item()
                        for f in val[0]]
            msg += f"  val acc {np.mean(np.array(pred) == np.asarray(val[1])):.3f}"
        print(msg)
    return model


# ======================================================================
# 5. NEW: Pretrained slide encoders (frozen; same weights for every slide, no training needed)
# ======================================================================
def hf_login():
    """Log in to Hugging Face from the HF_TOKEN environment variable (gated models)."""
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login
        login(token=token)


# FM name used in your HDF5 file names -> MIL-Lab encoder key and expected feature dim
FEATHER_ENCODERS = {"UNI": ("uni", 1024), "UNI2": ("uni_v2", 1536),
                    "CONCHv1.5": ("conch_v15", 768), "CONCHZ": ("conch_v15", 768)}  # check CONCHZ = CONCH v1.5


class FeatherSlideEncoder:
    """
    FEATHER-24K: ABMIL pretrained on PC-108 (108-class pan-cancer classification, 24K slides).
    Shao et al., 'Do Multiple Instance Learning Models Transfer?', ICML 2025.
    Returns the pre-classifier slide features (log_dict['slide_feats']).
    """
    def __init__(self, fm_name, in_dim, device=DEVICE):
        if fm_name not in FEATHER_ENCODERS:
            raise ValueError(f"FEATHER weights exist only for {list(FEATHER_ENCODERS)}, not {fm_name}")
        enc, dim = FEATHER_ENCODERS[fm_name]
        if in_dim != dim:
            raise ValueError(f"FEATHER-{enc} expects {dim}-d features, got {in_dim}")
        try:
            from src.builder import create_model          # MIL-Lab installed with `pip install -e .`
        except ImportError:
            from builder import create_model
        hf_login()
        self.device = device
        # num_classes is required by the builder; the head is not used for the slide embedding
        self.model = create_model(f"abmil.base.{enc}.pc108-24k", from_pretrained=True,
                                  num_classes=2).eval().to(device)

    @torch.no_grad()
    def __call__(self, feats, **_):
        _, log = self.model(to_tensor(feats, self.device), return_slide_feats=True)
        z = log["slide_feats"]
        z = z.detach().float().cpu().numpy() if torch.is_tensor(z) else np.asarray(z, dtype=np.float32)
        return z.reshape(-1)


class TitanSlideEncoder:
    """
    TITAN (Ding et al., Nature Medicine 2025). Input: CONCH v1.5 patch features (768-d, 512 px at 20x),
    their coordinates and coords.attrs['patch_size_level0'] from the same HDF5 file.
    patch_size_lv0 = patch side length in level-0 (full-resolution) pixels:
        512 px @ 20x on a 40x scan -> 1024 ; on a 20x scan -> 512.
    If the HDF5 has no 'patch_size_level0' attribute, pass --patch_size_lv0 on the command line.
    """
    def __init__(self, in_dim, device=DEVICE, patch_size_lv0=None):
        if in_dim != 768:
            raise ValueError(f"TITAN needs CONCH v1.5 features (768-d), got {in_dim}")
        from transformers import AutoModel
        hf_login()
        self.device = device
        self.patch_size_override = patch_size_lv0
        self.model = AutoModel.from_pretrained("MahmoodLab/TITAN", trust_remote_code=True).eval().to(device)

    @torch.inference_mode()
    def __call__(self, feats, raw_features=None, coords=None, patch_size_lv0=None, **_):
        psz = self.patch_size_override if self.patch_size_override is not None else patch_size_lv0
        if coords is None or psz is None:
            raise ValueError("TITAN needs 'coords' in the HDF5 file and a patch size "
                             "(coords.attrs['patch_size_level0'] or --patch_size_lv0)")
        x = torch.as_tensor(np.asarray(feats, dtype=np.float32), device=self.device)
        c = torch.as_tensor(np.asarray(coords, dtype=np.int64), device=self.device)
        if x.dim() == 2:                                  # TITAN expects [1, N, 768] and [1, N, 2]
            x = x.unsqueeze(0)
        if c.dim() == 2:
            c = c.unsqueeze(0)
        if x.shape[1] != c.shape[1]:
            raise ValueError(f"features ({x.shape[1]}) and coords ({c.shape[1]}) have different N")
        with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                            enabled=self.device.type == "cuda"):
            z = self.model.encode_slide_from_patch_features(x, c, int(psz))
        return z.float().cpu().numpy().reshape(-1)


class GigaPathSlideEncoder:
    """
    Prov-GigaPath LongNet slide encoder (Xu et al., Nature 2024). Input: GigaPath tile features (1536-d)
    and tile coordinates. Output: 768-d last-layer slide embedding. Requires a CUDA GPU.
    """
    def __init__(self, in_dim, device=DEVICE):
        if in_dim != 1536:
            raise ValueError(f"GigaPath slide encoder needs GigaPath tile features (1536-d), got {in_dim}")
        if device.type != "cuda":
            raise RuntimeError("The GigaPath slide encoder (dilated/flash attention) needs a CUDA GPU")
        import gigapath.slide_encoder as slide_encoder    # from github.com/prov-gigapath/prov-gigapath
        hf_login()
        self.device = device
        self.model = slide_encoder.create_model("hf_hub:prov-gigapath/prov-gigapath",
                                                "gigapath_slide_enc12l768d", 1536).eval().to(device)

    @torch.no_grad()
    def __call__(self, feats, coords=None, **_):
        if coords is None:
            raise ValueError("GigaPath slide encoder needs tile 'coords' in the HDF5 file")
        x = to_tensor(feats, self.device)                                  # [1, N, 1536]
        c = torch.as_tensor(np.asarray(coords, dtype=np.float32), device=self.device)
        c = c.unsqueeze(0) if c.dim() == 2 else c                          # [1, N, 2]
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = self.model(x, c, all_layer_embed=True)
        return out[-1].float().squeeze(0).cpu().numpy()


# ======================================================================
# 6. Main pipeline
# ======================================================================
TRAINING_FREE = {"MEAN", "MEAN_SD", "Sampler"}
LEARNABLE = {"AP", "MADELEINE", "HA_KMeans", "HA_Leiden", "HETAIROS"}
PRETRAINED = {"FEATHER", "TITAN", "GIGAPATH_SLIDE"}
ALL_METHODS = sorted(TRAINING_FREE) + sorted(LEARNABLE) + sorted(PRETRAINED)


def build_models(in_dim, methods, fm_name, hetairos_ckpt=None, patch_size_lv0=None):
    """Create each aggregator ONCE (fixed seed / pretrained weights), so all slides share the same weights."""
    set_seed()
    m = {}
    if "AP" in methods:
        m["AP"] = AttentionPool(in_dim)
    if "MADELEINE" in methods:
        m["MADELEINE"] = ABMILPool(in_dim)
    if methods & {"HA_KMeans", "HA_Leiden"}:
        m["HA"] = WSIHybridAggregator(in_dim=in_dim)
        m["HA_fusion"] = ClusterAttentionFusion(512)
    if "HETAIROS" in methods:
        h = HetairosAggregator(in_dim=in_dim)
        if hetairos_ckpt:
            h.load_state_dict(torch.load(hetairos_ckpt, map_location="cpu"), strict=False)
        m["HETAIROS"] = h
    for v in m.values():
        v.eval().to(DEVICE)
    # pretrained slide encoders (wrappers manage their own device / eval mode)
    if "FEATHER" in methods:
        m["FEATHER"] = FeatherSlideEncoder(fm_name, in_dim)
    if "TITAN" in methods:
        m["TITAN"] = TitanSlideEncoder(in_dim, patch_size_lv0=patch_size_lv0)
    if "GIGAPATH_SLIDE" in methods:
        m["GIGAPATH_SLIDE"] = GigaPathSlideEncoder(in_dim)
    return m


FEATURE_KEYS = ("features", "feats", "embeddings", "feature")
COORD_KEYS = ("coords", "coordinates", "coord")


def _first_key(f, keys):
    for k in keys:
        if k in f:
            return k
    return None


def read_features(path):
    """
    Returns dict with
      feats          : float32 [N, D]
      raw_features   : features exactly as stored
      coords         : [N, 2] patch coordinates (level-0 pixels) or None
      patch_size_lv0 : coords.attrs['patch_size_level0'] (int) or None
    """
    with h5py.File(path, "r") as f:
        fk = _first_key(f, FEATURE_KEYS)
        if fk is None:
            raise KeyError(f"no feature dataset in {os.path.basename(path)}; keys = {list(f.keys())}")
        raw = f[fk][:]
        ck = _first_key(f, COORD_KEYS)
        coords = f[ck][:] if ck else None
        psz = None
        if ck:
            psz = f[ck].attrs.get("patch_size_level0", f[ck].attrs.get("patch_size_lv0"))
        if psz is None:
            psz = f.attrs.get("patch_size_level0")
    feats = np.asarray(raw, dtype=np.float32)
    if feats.ndim == 3 and feats.shape[0] == 1:          # some pipelines store [1, N, D]
        feats = feats[0]
    if feats.ndim != 2 or feats.shape[0] == 0:
        raise ValueError(f"unexpected feature shape {feats.shape}")
    if coords is not None:
        coords = np.asarray(coords)
        if coords.ndim == 3 and coords.shape[0] == 1:
            coords = coords[0]
        if coords.shape[0] != feats.shape[0]:
            print(f"  [warn] coords ({coords.shape[0]}) != features ({feats.shape[0]}); coords ignored")
            coords = None
    if psz is not None:
        psz = int(np.asarray(psz).ravel()[0])
    return {"feats": feats, "raw_features": raw, "coords": coords, "patch_size_lv0": psz}


def resolve_h5_path(hdf5_dir, wsi_id, fm_name):
    """
    Layout:  <hdf5_dir>/<sample_id>_features/<sample_id>_<FM>.hdf5
    Falls back to <hdf5_dir>/<sample_id>/..., the .h5 extension and a case-insensitive match.
    Returns the path or None.
    """
    for sub in (f"{wsi_id}_features", wsi_id):
        d = os.path.join(hdf5_dir, sub)
        if not os.path.isdir(d):
            continue
        for ext in (".hdf5", ".h5"):
            p = os.path.join(d, f"{wsi_id}_{fm_name}{ext}")
            if os.path.isfile(p):
                return p
        target = f"{wsi_id}_{fm_name}".lower()               # case-insensitive fallback
        for fn in os.listdir(d):
            stem, ext = os.path.splitext(fn)
            if stem.lower() == target and ext.lower() in (".hdf5", ".h5"):
                return os.path.join(d, fn)
    return None


def inspect_h5(path):
    """Print the structure of one HDF5 file (datasets, shapes, attributes)."""
    print(f"\n--- {path}")
    with h5py.File(path, "r") as f:
        for k, v in f.attrs.items():
            print(f"  file attr {k} = {v}")
        def show(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"  {name}: shape={obj.shape} dtype={obj.dtype}")
                for ak, av in obj.attrs.items():
                    print(f"      attr {ak} = {av}")
        f.visititems(show)


class Tee:
    """Write everything printed to the console into a log file as well."""
    def __init__(self, path):
        self.file = open(path, "a", buffering=1)
        self.stdout = sys.stdout

    def write(self, msg):
        self.stdout.write(msg); self.file.write(msg)

    def flush(self):
        self.stdout.flush(); self.file.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        self.file.close()
        return False


def feature_aggregation_from_FMs_rep(data_log_path, patches_hdf5_dir, fm_name, methods, output_dir,
                                     hetairos_ckpt=None, label_col="directory_name",
                                     patch_size_lv0=None, limit=None):
    methods = set(methods)
    unknown = methods - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"Unknown methods {unknown}; choose from {ALL_METHODS}")
    untrained = (methods & LEARNABLE) - ({"HETAIROS"} if hetairos_ckpt else set())
    if untrained:
        print(f"WARNING: {sorted(untrained)} are UNTRAINED (fixed random weights). Their embeddings are only "
              "placeholders; train them with a classification head before using them for analysis.")

    df = pd.read_csv(data_log_path)
    if "sample_id" not in df.columns:
        raise KeyError(f"'sample_id' column not found in {data_log_path}; columns = {list(df.columns)}")
    if label_col not in df.columns:
        print(f"WARNING: label column '{label_col}' not in CSV; labels will be empty strings. "
              f"Available columns: {list(df.columns)}")
    df = df.dropna(subset=["sample_id"]).copy()
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    n_rows = len(df)
    df = df.drop_duplicates(subset="sample_id", keep="first")   # one embedding per slide
    if len(df) < n_rows:
        print(f"note: dropped {n_rows - len(df)} duplicate sample_id rows")
    if limit:
        df = df.head(limit)
    print(f"{fm_name}: {len(df)} slides listed in CSV")

    fm_dir = os.path.join(output_dir, fm_name)              # all outputs and logs for this FM go here
    os.makedirs(fm_dir, exist_ok=True)
    results = {m: [] for m in methods}
    ids, labels, n_patches, skipped = [], [], [], []
    models, in_dim = None, None

    for _, row in df.iterrows():
        wsi_id = row["sample_id"]
        wsi_label = row[label_col] if label_col in df.columns else ""
        h5 = resolve_h5_path(patches_hdf5_dir, wsi_id, fm_name)
        if h5 is None:
            print(f"[skip] {wsi_id}: no file {wsi_id}_features/{wsi_id}_{fm_name}.hdf5")
            skipped.append((wsi_id, "file not found"))
            continue
        try:
            data = read_features(h5)
        except (OSError, KeyError, ValueError) as e:
            print(f"[skip] {wsi_id}: {e}")
            skipped.append((wsi_id, str(e)))
            continue
        feats = data["feats"]

        if models is None:                                # build once, using the real feature dim
            in_dim = feats.shape[1]
            print(f"feature dim for {fm_name}: {in_dim}  "
                  f"(coords: {'yes' if data['coords'] is not None else 'NO'}, "
                  f"patch_size_level0: {data['patch_size_lv0']})")
            if "TITAN" in methods and data["coords"] is None:
                print("WARNING: no 'coords' dataset in the HDF5 -> TITAN cannot run on these files.")
            models = build_models(in_dim, methods, fm_name, hetairos_ckpt, patch_size_lv0)
        elif feats.shape[1] != in_dim:
            print(f"[skip] {wsi_id}: feature dim {feats.shape[1]} != {in_dim}")
            skipped.append((wsi_id, f"feature dim {feats.shape[1]}"))
            continue

        out = {}
        try:
            if methods & TRAINING_FREE:
                st = stats_aggregation(feats)
                out.update({k: v for k, v in st.items() if k in methods})
            with torch.no_grad():
                x = to_tensor(feats)
                if "AP" in methods:
                    out["AP"] = models["AP"](x).squeeze(0).cpu().numpy()
                if "MADELEINE" in methods:
                    out["MADELEINE"] = models["MADELEINE"](x).squeeze(0).cpu().numpy()
                del x
            if "HA_KMeans" in methods:
                out["HA_KMeans"] = cluster_hybrid_aggregate(feats, models["HA"], models["HA_fusion"],
                                                            kmeans_labels(feats))
            if "HA_Leiden" in methods:
                out["HA_Leiden"] = cluster_hybrid_aggregate(feats, models["HA"], models["HA_fusion"],
                                                            leiden_labels(feats))
            if "HETAIROS" in methods:
                out["HETAIROS"] = hetairos_slide_aggregation(feats, models["HETAIROS"])
            for m in methods & PRETRAINED:
                out[m] = models[m](**data)
        except (ValueError, RuntimeError) as e:            # missing coords, CUDA OOM, ...
            print(f"[skip] {wsi_id}: {e}")
            skipped.append((wsi_id, str(e)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        for m in methods:
            results[m].append(np.asarray(out[m], dtype=np.float32))
        ids.append(wsi_id); labels.append(wsi_label); n_patches.append(feats.shape[0])

        methods_str = ", ".join(f"{m}:{out[m].shape[0]}" for m in sorted(methods))
        print(f"[{len(ids)}/{len(df)}] {wsi_id}: {feats.shape[0]} patches x {feats.shape[1]} -> {methods_str}")

    # ---------------- save: <output_dir>/<FM>/<FM>_<METHOD>.npy + <FM>_<METHOD>_case_ids.csv ----------------
    if skipped:
        sk = os.path.join(fm_dir, f"{fm_name}_skipped.csv")
        pd.DataFrame(skipped, columns=["sample_id", "reason"]).to_csv(sk, index=False)
        print(f"{len(skipped)} slides skipped -> {sk}")
    if not ids:
        raise RuntimeError("No slides were processed; check paths, FM name and the skipped list.")

    # row i of every <FM>_<METHOD>.npy is case ids[i] (a slide is kept only if ALL methods succeeded)
    case_df = pd.DataFrame({"row_index": np.arange(len(ids)), "sample_id": ids,
                            "label": labels, "n_patches": n_patches})
    case_df.to_csv(os.path.join(fm_dir, f"{fm_name}_case_ids.csv"), index=False)

    summary = []
    for m in sorted(methods):
        arr = np.stack(results[m]).astype(np.float32)          # [n_cases, dim]
        assert arr.shape[0] == len(ids)
        npy = os.path.join(fm_dir, f"{fm_name}_{m}.npy")
        np.save(npy, arr)
        case_df.to_csv(os.path.join(fm_dir, f"{fm_name}_{m}_case_ids.csv"), index=False)
        summary.append({"method": m, "file": os.path.basename(npy),
                        "n_cases": arr.shape[0], "dim": arr.shape[1]})
        print(f"saved {npy}: {arr.shape}")
    pd.DataFrame(summary).to_csv(os.path.join(fm_dir, f"{fm_name}_summary.csv"), index=False)
    print(f"\nAll {len(ids)} WSIs processed for {fm_name}.")


# ======================================================================
if __name__ == "__main__":

    ROOT_CSV = ("/path_to_data_log_for_the_processed_HDF5/logs")
    # /EDB_Logs_all.csv
    ROOT = ("/root_path_to_the_database/")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_log", default=f"{ROOT_CSV}/HDF5_patching_logs_completed.csv")
    ap.add_argument("--hdf5_dir", default=f"{ROOT}/patches_HDF5_FMs_features")
    ap.add_argument("--output_dir", default=f"{ROOT}/patches_HDF5_FMs_features_agr")
    ap.add_argument("--fms", nargs="+", default=["H0mini"],
                    help="FM suffix in the file names, e.g. CONCHZ UNI2 Virchow2 H0mini GigaPath Phikonv2")
    #ap.add_argument("--methods", nargs="+", default=["MADELEINE", "TITAN", "Sampler", "AP"], choices=ALL_METHODS)
    #ap.add_argument("--methods", nargs="+", default=["TITAN"], choices=ALL_METHODS)
    ap.add_argument("--methods", nargs="+", default=["HETAIROS","MADELEINE", "Sampler", "AP"], choices=ALL_METHODS)

    #ap.add_argument("--methods", nargs="+", default=PRETRAINED, choices=ALL_METHODS)
    ap.add_argument("--label_col", default="directory_name", help="CSV column used as slide label")
    ap.add_argument("--patch_size_lv0", type=int, default=None,
                    help="TITAN: patch size in level-0 pixels, used if the HDF5 lacks "
                         "coords.attrs['patch_size_level0'] (512 px @ 20x on a 40x scan = 1024)")
    ap.add_argument("--hetairos_ckpt", default=None, help="state_dict of a trained HetairosAggregator")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N slides (testing)")
    ap.add_argument("--inspect", action="store_true",
                    help="print the HDF5 structure of the first matching file per FM and exit")
    args = ap.parse_args()

    if args.inspect:
        ids = pd.read_csv(args.data_log)["sample_id"].dropna().astype(str).str.strip()
        for fm in args.fms:
            path = next((p for p in (resolve_h5_path(args.hdf5_dir, i, fm) for i in ids) if p), None)
            if path:
                inspect_h5(path)
            else:
                print(f"no {fm} file found under {args.hdf5_dir}")
        raise SystemExit(0)

    for fm in args.fms:
        fm_dir = os.path.join(args.output_dir, fm)
        os.makedirs(fm_dir, exist_ok=True)
        with Tee(os.path.join(fm_dir, f"{fm}_run_log.txt")):
            print(f"\n===== {fm} | {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | methods {args.methods} =====")
            print(f"data_log: {args.data_log}\nhdf5_dir: {args.hdf5_dir}\noutput  : {fm_dir}")
            feature_aggregation_from_FMs_rep(args.data_log, args.hdf5_dir, fm, args.methods, args.output_dir,
                                             hetairos_ckpt=args.hetairos_ckpt,
                                             label_col=args.label_col, patch_size_lv0=args.patch_size_lv0,
                                             limit=args.limit)
