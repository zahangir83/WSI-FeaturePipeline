#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  8 17:00:26 2025

@author: malom
"""

import os
import re
import glob
import h5py
import numpy as np
import openslide
from PIL import Image
from skimage.color import rgb2hsv
from skimage.morphology import remove_small_objects, binary_closing, disk
from multiprocessing import Pool, cpu_count
import json
import pandas as pd
import cv2
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
import pdb
import time
import shutil
import traceback
import multiprocessing as mp
from datetime import datetime

def create_data_logs(root_dir, file_saving_path):
    # Allowed file extensions
    allowed_ext = {".svs", ".ndpi", ".tif", ".tiff"}

    data = []

    # Walk through ALL subdirectories
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for file in filenames:
            ext = os.path.splitext(file)[1].lower()

            if ext in allowed_ext:
                full_path = os.path.join(dirpath, file)

                # sample_id = filename without extension
                sample_id = os.path.splitext(file)[0]

                # Directory relative to root_dir
                rel_dir = os.path.relpath(dirpath, root_dir)

                data.append([sample_id, rel_dir, full_path])

    # Create DataFrame
    df = pd.DataFrame(
        data,
        columns=["sample_id", "directory_name", "path"]
    )

    # Save CSV
    save_path = os.path.join(file_saving_path, "data_logs.csv")
    df.to_csv(save_path, index=False)

    print(f"CSV file generated: {save_path}")
    
    return df

# ==========================
#  OTSU TISSUE MASK FUNCTION
# ==========================
def get_tissue_mask_with_OSTU(slide, mask_level=3):
    """
    img: RGB patch (H, W, 3)
    return: tissue_mask (boolean), tissue_ratio (0–1)
    """
    
    thumbnail = np.array(slide.read_region(
                        (0, 0),
                        mask_level,
                        slide.level_dimensions[mask_level]
                    ))[..., :3]
    
    gray = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, otsu_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)

    #tissue_ratio = np.sum(otsu_mask > 0) / otsu_mask.size
    
    # Tissue mask (Otsu → tissue is dark → invert)
    tissue_mask = otsu_mask > 128  # True = tissue
    
    return tissue_mask.astype(np.uint8)


# ------------------------------------------------------------
# FUNCTION: Generate tissue mask from WSI at lower resolution
# ------------------------------------------------------------
def generate_tissue_mask_with_OTSU(slide, mask_level=3):
    """
    Reads WSI at mask_level, converts to grayscale, applies Otsu threshold.
    Returns a binary mask and scale factor.
    """
    dims = slide.level_dimensions[mask_level]
    img = np.array(slide.read_region((0, 0), mask_level, dims))[..., :3]
    gray = rgb2gray(img)

    thresh = threshold_otsu(gray)
    mask = gray > thresh  # tissue = dark
    
    # level0_dims = slide.level_dimensions[0]
    # scale_x = level0_dims[0] / dims[0]
    # scale_y = level0_dims[1] / dims[1]

    return mask.astype(np.uint8) #, scale_x, scale_y

def generate_tissue_mask_with_OTSU_auto_lowest_res(slide):
    """
    Automatically use the lowest-resolution level
    """
    lowest_level = slide.level_count - 1

    thumbnail = np.array(
        slide.read_region(
            (0, 0),
            lowest_level,
            slide.level_dimensions[lowest_level]
        )
    )[..., :3]

    gray = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, otsu_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV)
    
    #tissue_ratio = np.sum(otsu_mask > 0) / otsu_mask.size
    
    # Tissue mask (Otsu → tissue is dark → invert)
    tissue_mask = otsu_mask > 128  # True = tissue

    return tissue_mask.astype(np.uint8), thumbnail, lowest_level

# ------------------------------
# 1. Better tissue segmentation
# ------------------------------
def generate_tissue_mask_hsv(slide, mask_level=3):
    thumbnail = np.array(slide.read_region(
                        (0, 0),
                        mask_level,
                        slide.level_dimensions[mask_level]
                    ))[..., :3]

    hsv = rgb2hsv(thumbnail)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    tissue_mask = (S > 0.2) & (V < 0.9)

    tissue_mask = binary_closing(tissue_mask, disk(3))
    tissue_mask = remove_small_objects(tissue_mask, min_size=800)

    return tissue_mask.astype(np.uint8)



# ------------------------------
# 2. Process single WSI
# ------------------------------
def process_single_wsi(args):
    wsi_path, patch_size, patches_saving_dir, mask_level = args

    slide = openslide.OpenSlide(wsi_path)
    width, height = slide.dimensions
    pw, ph = patch_size

    base_name = os.path.splitext(os.path.basename(wsi_path))[0]
    print(f"\nProcessing WSI: {base_name}")

    # Create folders
    patch_dir = os.path.join(patches_saving_dir, base_name + "_patches")
    os.makedirs(patch_dir, exist_ok=True)
    log_dir = os.path.join(patches_saving_dir, base_name + "_patches_logs")
    os.makedirs(log_dir, exist_ok=True)


    ### >>>>>>>>>>>>>>>>>>>>> Generate example mask and save <<<<<<<<<<<<<<<<<<<
    # -----------------------------------
    # Generate tissue mask (AUTO LEVEL)
    # -----------------------------------
    tissue_mask_lowres, lowres_img, mask_level = generate_tissue_mask_with_OTSU_auto_lowest_res(slide)
    
    # -----------------------------------
    # Save visualization images
    # -----------------------------------
    vis_dir = os.path.join(patches_saving_dir, base_name + "_visualization")
    os.makedirs(vis_dir, exist_ok=True)

    Image.fromarray(lowres_img).save(
        os.path.join(vis_dir, f"{base_name}_lowest_level_L{mask_level}.jpg")
    )

    Image.fromarray((tissue_mask_lowres * 255).astype(np.uint8)).save(
        os.path.join(vis_dir, f"{base_name}_tissue_mask_L{mask_level}.png")
    )

    print(f"Saved visualization at level {mask_level}")
    
      
    # -----------------------------------
    # Saving is done for visualization 
    # -----------------------------------
    
    #tissue_mask_lowres = generate_tissue_mask_hsv(slide, mask_level)
    tissue_mask_lowres = get_tissue_mask_with_OSTU(slide, mask_level)

    
    low_w, low_h = slide.level_dimensions[mask_level]
    scale_x = width / low_w
    scale_y = height / low_h

    patch_paths = []
    labels = []
    idx = 0

    for y in range(0, height, ph):
        for x in range(0, width, pw):
            if (x + pw <= width) and (y + ph <= height):
                mx1, my1 = int(x / scale_x), int(y / scale_y)
                mx2, my2 = int((x + pw) / scale_x), int((y + ph) / scale_y)
                mask_crop = tissue_mask_lowres[my1:my2, mx1:mx2]

                if mask_crop.size == 0:
                    continue

                tissue_ratio = np.mean(mask_crop)

                if tissue_ratio < 0.50:  # Keep patches ≥50% tissue
                    continue

                patch = slide.read_region((x, y), 0, (pw, ph))
                patch = np.array(patch)[..., :3]

                patch_name = f"{base_name}_{idx}_({y},{x}).jpg"
                patch_path = os.path.join(patch_dir, patch_name)
                Image.fromarray(patch).save(patch_path)

                patch_paths.append(patch_path)
                labels.append(base_name)
                idx += 1

    slide.close()

    # Save logs
    log_data = {
        "IDs": base_name,
        "height": height,
        "width": width,
        "patch_width": pw,
        "patch_height": ph,
        "num_patches": idx,
        "patch_paths": patch_paths,
    }
    with open(os.path.join(log_dir, "image_patching_log.json"), "w") as fp:
        json.dump(log_data, fp, indent=4)
    pd.DataFrame({"filename": patch_paths}).to_csv(os.path.join(log_dir, "patch_paths.csv"), index=False)
    pd.DataFrame({"Labels": labels}).to_csv(os.path.join(log_dir, "image_labels.csv"), index=False)

    print(f"✔ Completed {base_name}: {idx} patches kept.")
    return base_name


# ------------------------------
# 2. Process single WSI
# ------------------------------
def process_single_wsi_save_as_npz(args):
    wsi_path, patch_size, patches_saving_dir, mask_level = args

    slide = openslide.OpenSlide(wsi_path)
    width, height = slide.dimensions
    pw, ph = patch_size

    base_name = os.path.splitext(os.path.basename(wsi_path))[0]
    print(f"\nProcessing WSI: {base_name}")

    # Create folders
    patch_dir = os.path.join(patches_saving_dir, base_name + "_patches")
    os.makedirs(patch_dir, exist_ok=True)
    patch_npz_dir = os.path.join(patches_saving_dir, base_name + "_npz")
    os.makedirs(patch_npz_dir, exist_ok=True)
    log_dir = os.path.join(patches_saving_dir, base_name + "_patches_logs")
    os.makedirs(log_dir, exist_ok=True)

    # -----------------------------------
    # Generate tissue mask (AUTO LEVEL)
    # -----------------------------------
    tissue_mask_lowres, lowres_img, mask_level = generate_tissue_mask_with_OTSU_auto_lowest_res(slide)

    # -----------------------------------
    # Save visualization images
    # -----------------------------------
    vis_dir = os.path.join(patches_saving_dir, base_name + "_visualization")
    os.makedirs(vis_dir, exist_ok=True)

    Image.fromarray(lowres_img).save(
        os.path.join(vis_dir, f"{base_name}_lowest_level_L{mask_level}.jpg")
    )
    Image.fromarray((tissue_mask_lowres * 255).astype(np.uint8)).save(
        os.path.join(vis_dir, f"{base_name}_tissue_mask_L{mask_level}.png")
    )
    print(f"Saved visualization at level {mask_level}")

    # -----------------------------------
    # Tissue mask used for patch filtering
    # -----------------------------------
    tissue_mask_lowres = get_tissue_mask_with_OSTU(slide, mask_level)

    low_w, low_h = slide.level_dimensions[mask_level]
    scale_x = width / low_w
    scale_y = height / low_h

    patches = []   # collected patches (kept in memory, not saved individually)
    coords = []    # (y, x) top-left coordinates at level 0
    labels = []
    idx = 0

    for y in range(0, height, ph):
        for x in range(0, width, pw):
            if (x + pw <= width) and (y + ph <= height):
                mx1, my1 = int(x / scale_x), int(y / scale_y)
                mx2, my2 = int((x + pw) / scale_x), int((y + ph) / scale_y)
                mask_crop = tissue_mask_lowres[my1:my2, mx1:mx2]

                if mask_crop.size == 0:
                    continue

                tissue_ratio = np.mean(mask_crop)
                if tissue_ratio < 0.50:  # Keep patches ≥50% tissue
                    continue

                patch = slide.read_region((x, y), 0, (pw, ph))
                patch = np.array(patch)[..., :3]          # (ph, pw, 3), uint8

                # Reorder to (width, height, channel) as requested
                #patch = np.transpose(patch, (1, 0, 2))    # (pw, ph, 3)

                patches.append(patch)
                coords.append((y, x))
                labels.append(base_name)
                idx += 1

    slide.close()

    # -----------------------------------
    # Save all patches into a single 4D .npz
    # Shape: (num_patches, width, height, channels)
    # -----------------------------------
    if idx > 0:
        patches_arr = np.stack(patches, axis=0).astype(np.uint8)
        coords_arr = np.array(coords, dtype=np.int64)
    else:
        patches_arr = np.empty((0, pw, ph, 3), dtype=np.uint8)
        coords_arr = np.empty((0, 2), dtype=np.int64)

    file_name = f"{base_name}.npz"
    file_saving_path = os.path.join(patch_npz_dir, file_name)
    np.savez_compressed(file_saving_path, patches=patches_arr, coords=coords_arr)
    print(f"Saved {idx} patches to {file_saving_path} with shape {patches_arr.shape}")

    del patches  # free the list now that the array is written

    # Save logs
    log_data = {
        "IDs": base_name,
        "height": height,
        "width": width,
        "patch_width": pw,
        "patch_height": ph,
        "num_patches": idx,
        "npz_path": file_saving_path,
        "npz_shape": list(patches_arr.shape),
        "array_layout": "(num_patches, width, height, channels)",
    }
    with open(os.path.join(log_dir, "image_patching_log.json"), "w") as fp:
        json.dump(log_data, fp, indent=4)

    pd.DataFrame({
        "patch_index": np.arange(idx),
        "y": coords_arr[:, 0],
        "x": coords_arr[:, 1],
    }).to_csv(os.path.join(log_dir, "patch_coords.csv"), index=False)
    pd.DataFrame({"Labels": labels}).to_csv(os.path.join(log_dir, "image_labels.csv"), index=False)

    print(f"✔ Completed {base_name}: {idx} patches kept.")
    return base_name

# ------------------------------
# 3. Parallel extraction from CSV
# ------------------------------
def extract_patches_from_csv(csv_file, patch_size, patches_saving_dir, mask_level=3):
    df = pd.read_csv(csv_file)
    df = df[df['path'].notna()]  # Ignore missing paths

    jobs = [(row['path'], patch_size, patches_saving_dir, mask_level) for idx, row in df.iterrows()]

    print(f"Starting multiprocessing with {cpu_count()} CPUs…")
    with Pool(processes=cpu_count()) as pool:
        #results = pool.map(process_single_wsi, jobs)
        results = pool.map(process_single_wsi_save_as_npz, jobs) # if you like to save as npz file ... 

    print("\nAll WSIs processed.")
    return results

# =============================================================================
# HDF5 PATCH STORAGE UTILITIES
# =============================================================================

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"
}

WSI_EXTENSIONS = {
    ".svs", ".ndpi", ".tif", ".tiff", ".mrxs", ".scn",
    ".vms", ".vmu", ".bif", ".svslide"
}


def find_images(directory):
    """Return supported image files under a directory, sorted by path."""
    paths = []
    if not os.path.isdir(directory):
        return paths

    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames.sort()
        for filename in filenames:
            if os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.join(dirpath, filename))

    return sorted(paths)


def find_wsi_files(case_dir, output_root=None):
    """
    Find WSI files in a case directory, excluding generated patch/output folders.
    """
    paths = []
    excluded_suffixes = (
        "_patches", "_patches_hdf5", "_patches_logs",
        "_visualization", "_npz"
    )
    output_root_abs = os.path.abspath(output_root) if output_root else None

    for dirpath, dirnames, filenames in os.walk(case_dir):
        # Do not search generated patch folders or the output folder.
        kept_dirs = []
        for dirname in dirnames:
            candidate = os.path.abspath(os.path.join(dirpath, dirname))
            if dirname.endswith(excluded_suffixes):
                continue
            if output_root_abs and (
                candidate == output_root_abs
                or candidate.startswith(output_root_abs + os.sep)
            ):
                continue
            kept_dirs.append(dirname)
        dirnames[:] = sorted(kept_dirs)

        for filename in filenames:
            if os.path.splitext(filename)[1].lower() in WSI_EXTENSIONS:
                paths.append(os.path.join(dirpath, filename))

    return sorted(set(paths))


def _coordinates_from_filename(path):
    """
    Parse coordinates from names like sample_12_(y,x).jpg.
    Returns (y, x), or (-1, -1) when unavailable.
    """
    name = os.path.basename(path)
    match = re.search(r"_\((-?\d+),\s*(-?\d+)\)", name)
    if match:
        return int(match.group(1)), int(match.group(2))
    return -1, -1


def existing_patch_iterator(image_paths, patch_size):
    """
    Yield (RGB image, y, x, source_name) from existing patch images.
    Images with dimensions different from patch_size are resized.
    """
    pw, ph = patch_size

    for path in image_paths:
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                if image.size != (pw, ph):
                    image = image.resize(
                        (pw, ph), Image.Resampling.BILINEAR
                    )
                array = np.asarray(image, dtype=np.uint8)

            y, x = _coordinates_from_filename(path)
            yield array, y, x, path

        except Exception as exc:
            print(f"[WARNING] Could not read patch '{path}': {exc}")


def wsi_patch_iterator(wsi_path, patch_size, tissue_threshold=0.50, vis_dir=None):
    """
    Stream tissue-rich patches from one WSI.

    vis_dir: where to save the thumbnail / tissue-mask images. None keeps the
    original behaviour (a <name>_visualization folder beside the WSI).

    Uses the existing OTSU functions in this file:
      generate_tissue_mask_with_OTSU_auto_lowest_res()
      get_tissue_mask_with_OSTU()

    Yields (RGB image, y, x, source_name). Coordinates are at WSI level 0.
    """
    pw, ph = patch_size
    slide = openslide.OpenSlide(wsi_path)

    try:
        width, height = slide.dimensions

        tissue_mask_lowres, lowres_img, mask_level = (
            generate_tissue_mask_with_OTSU_auto_lowest_res(slide)
        )

        base_name = os.path.splitext(os.path.basename(wsi_path))[0]
        # Save the same mask/thumbnail visualizations as the existing pipeline.
        # These are placed beside the case folder, not inside the source patch dir.
        if vis_dir is None:
            vis_dir = os.path.join(os.path.dirname(wsi_path), f"{base_name}_visualization")
        os.makedirs(vis_dir, exist_ok=True)

        Image.fromarray(lowres_img).save(
            os.path.join(vis_dir, f"{base_name}_lowest_level_L{mask_level}.jpg")
        )
        Image.fromarray(
            (tissue_mask_lowres * 255).astype(np.uint8)
        ).save(
            os.path.join(vis_dir, f"{base_name}_tissue_mask_L{mask_level}.png")
        )

        tissue_mask_lowres = get_tissue_mask_with_OSTU(slide, mask_level)
        low_w, low_h = slide.level_dimensions[mask_level]
        scale_x = width / low_w
        scale_y = height / low_h

        for y in range(0, height - ph + 1, ph):
            for x in range(0, width - pw + 1, pw):
                mx1 = max(0, int(x / scale_x))
                my1 = max(0, int(y / scale_y))
                mx2 = min(low_w, int((x + pw) / scale_x))
                my2 = min(low_h, int((y + ph) / scale_y))

                mask_crop = tissue_mask_lowres[my1:my2, mx1:mx2]
                if mask_crop.size == 0:
                    continue
                if float(np.mean(mask_crop)) < tissue_threshold:
                    continue

                patch = slide.read_region((x, y), 0, (pw, ph)).convert("RGB")
                yield (
                    np.asarray(patch, dtype=np.uint8),
                    y,
                    x,
                    f"{base_name}_({y},{x})",
                )
    finally:
        slide.close()


def write_hdf5_batches(
    image_iter,
    output_h5,
    batch_size,
    patch_size,
    metadata=None,
):
    """
    Write image_iter incrementally to HDF5 without accumulating all patches.

    HDF5 datasets:
      images:       (N, patch_height, patch_width, 3), uint8
      coords:       (N, 2), int64, coordinate order (y, x)
      source_names: (N,), UTF-8 strings
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    pw, ph = patch_size
    os.makedirs(os.path.dirname(output_h5) or ".", exist_ok=True)

    # A smaller HDF5 storage chunk can be more efficient when reading partial batches.
    storage_chunk_n = max(1, min(batch_size, 16))
    metadata_chunk_n = max(1, min(batch_size, 1024))
    string_dtype = h5py.string_dtype(encoding="utf-8")

    count = 0
    image_batch, coord_batch, name_batch = [], [], []

    with h5py.File(output_h5, "w") as h5:
        images_ds = h5.create_dataset(
            "images",
            shape=(0, ph, pw, 3),
            maxshape=(None, ph, pw, 3),
            dtype=np.uint8,
            chunks=(storage_chunk_n, ph, pw, 3),
            compression="lzf",
        )
        coords_ds = h5.create_dataset(
            "coords",
            shape=(0, 2),
            maxshape=(None, 2),
            dtype=np.int64,
            chunks=(metadata_chunk_n, 2),
        )
        names_ds = h5.create_dataset(
            "source_names",
            shape=(0,),
            maxshape=(None,),
            dtype=string_dtype,
            chunks=(metadata_chunk_n,),
        )

        def flush_batch():
            nonlocal count
            if not image_batch:
                return

            n = len(image_batch)
            end = count + n
            images_ds.resize((end, ph, pw, 3))
            coords_ds.resize((end, 2))
            names_ds.resize((end,))

            images_ds[count:end] = np.stack(image_batch, axis=0)
            coords_ds[count:end] = np.asarray(coord_batch, dtype=np.int64)
            names_ds[count:end] = name_batch

            count = end
            image_batch.clear()
            coord_batch.clear()
            name_batch.clear()

        for image, y, x, source_name in image_iter:
            image = np.asarray(image)

            if image.shape != (ph, pw, 3):
                raise ValueError(
                    f"Patch '{source_name}' has shape {image.shape}; "
                    f"expected {(ph, pw, 3)}. Check patch_size ordering."
                )

            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)

            image_batch.append(image)
            coord_batch.append((int(y), int(x)))
            name_batch.append(str(source_name))

            if len(image_batch) >= batch_size:
                flush_batch()

        flush_batch()

        h5.attrs["num_patches"] = count
        h5.attrs["patch_width"] = pw
        h5.attrs["patch_height"] = ph
        h5.attrs["array_layout"] = "NHWC"
        h5.attrs["coordinate_order"] = "(y, x); -1 indicates unknown coordinates"

        for key, value in (metadata or {}).items():
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value)
            h5.attrs[key] = value

    return count


def process_wsi_files_to_hdf5(
    wsi_paths,
    output_h5,
    batch_size,
    patch_size,
    case_id,
    tissue_threshold=0.50,
):
    """Extract and combine patches from all WSIs for one case into one HDF5."""
    def all_patches():
        for wsi_path in wsi_paths:
            print(f"  Extracting WSI: {wsi_path}")
            yield from wsi_patch_iterator(
                wsi_path,
                patch_size,
                tissue_threshold=tissue_threshold,
            )

    return write_hdf5_batches(
        image_iter=all_patches(),
        output_h5=output_h5,
        batch_size=batch_size,
        patch_size=patch_size,
        metadata={
            "case_id": case_id,
            "source_type": "extracted_from_wsi",
            "source_wsi_files": wsi_paths,
        },
    )


def save_case_patches_as_hdf5(
    data_root,
    batch_size,
    patch_size,
    data_saving_path,
    tissue_threshold=0.50,
):
    """
    Convert existing patch images or extract patches from WSIs, one case at a time.

    Parameters
    ----------
    data_root : str
        Root directory containing case_ID subdirectories, e.g. 'test_wsi/'.
    batch_size : int
        Number of patches buffered before each HDF5 write.
    patch_size : tuple
        (width, height), matching the convention in the supplied NPZ code.
    data_saving_path : str
        Root output directory for case_ID_patches_hdf5 folders.
    tissue_threshold : float
        Minimum fraction of tissue-mask pixels required for a WSI patch.

    Returns
    -------
    pandas.DataFrame
        One summary row per case.
    """
    data_root = os.path.abspath(data_root)
    data_saving_path = os.path.abspath(data_saving_path)

    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"data_root does not exist: {data_root}")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if len(patch_size) != 2 or min(patch_size) < 1:
        raise ValueError("patch_size must contain positive (width, height).")

    os.makedirs(data_saving_path, exist_ok=True)

    case_dirs = sorted(
        os.path.join(data_root, name)
        for name in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, name))
    )

    results = []

    for case_dir in case_dirs:
        case_id = os.path.basename(os.path.normpath(case_dir))
        patch_dir = os.path.join(case_dir, f"{case_id}_patches")
        output_dir = os.path.join(
            data_saving_path, f"{case_id}_patches_hdf5"
        )
        output_h5 = os.path.join(output_dir, f"{case_id}.h5")
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'=' * 70}\nCase: {case_id}")

        try:
            patch_paths = find_images(patch_dir)

            if patch_paths:
                source_type = "existing_patch_images"
                print(f"Found {len(patch_paths)} existing patches.")
                count = write_hdf5_batches(
                    image_iter=existing_patch_iterator(patch_paths, patch_size),
                    output_h5=output_h5,
                    batch_size=batch_size,
                    patch_size=patch_size,
                    metadata={
                        "case_id": case_id,
                        "source_type": source_type,
                        "source_patch_dir": patch_dir,
                    },
                )
            else:
                wsi_paths = find_wsi_files(case_dir, output_root=data_saving_path)
                if not wsi_paths:
                    print("No patch images or WSI files found; skipping.")
                    results.append({
                        "case_id": case_id,
                        "status": "skipped",
                        "source_type": "none",
                        "num_patches": 0,
                        "hdf5_path": "",
                        "error": "No patch images or supported WSI files found",
                    })
                    continue

                source_type = "extracted_from_wsi"
                print(
                    f"No existing patches found. Extracting from "
                    f"{len(wsi_paths)} WSI file(s)."
                )
                count = process_wsi_files_to_hdf5(
                    wsi_paths=wsi_paths,
                    output_h5=output_h5,
                    batch_size=batch_size,
                    patch_size=patch_size,
                    case_id=case_id,
                    tissue_threshold=tissue_threshold,
                )

            summary = {
                "case_id": case_id,
                "status": "completed" if count > 0 else "empty",
                "source_type": source_type,
                "num_patches": int(count),
                "patch_size": list(patch_size),
                "batch_size": int(batch_size),
                "hdf5_path": output_h5,
            }

            with open(
                os.path.join(output_dir, "metadata.json"),
                "w",
                encoding="utf-8",
            ) as fp:
                json.dump(summary, fp, indent=4)

            print(f"Saved {count} patches to: {output_h5}")
            results.append({**summary, "error": ""})

        except Exception as exc:
            print(f"[ERROR] Case {case_id}: {exc}")
            results.append({
                "case_id": case_id,
                "status": "error",
                "source_type": "error",
                "num_patches": 0,
                "hdf5_path": output_h5,
                "error": str(exc),
            })

    result_df = pd.DataFrame(results)
    summary_csv = os.path.join(
        data_saving_path, "hdf5_conversion_summary.csv"
    )
    result_df.to_csv(summary_csv, index=False)
    print(f"\nAll cases processed. Summary saved to: {summary_csv}")

    if not result_df.empty:
        print("\nStatus summary:")
        print(result_df["status"].value_counts().to_string())
        print("Total patches saved:", int(result_df["num_patches"].sum()))

    return result_df


def read_hdf5_batches(h5_path, batch_size=1024):
    """
    Example generator for testing/inference.
    Yields (images, coords, source_names) for each batch.
    """
    with h5py.File(h5_path, "r") as h5:
        images_ds = h5["images"]
        coords_ds = h5["coords"]
        names_ds = h5["source_names"]

        n = images_ds.shape[0]
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            yield (
                images_ds[start:end],
                coords_ds[start:end],
                names_ds[start:end].astype(str),
            )


# =============================================================================
# COMET: CSV-DRIVEN PATCHING WITH CORRUPTED-SLIDE HANDLING
# =============================================================================
#
# Input CSV columns (COMET_histology_data_all_logs_final_list.csv):
#     sample_id, directory_name, path
#
# Output layout (compatible with hdf5_foundation_model_feature_extraction.py):
#     <data_saving_path>/<sample_id>_patches_hdf5/<sample_id>.h5
#     <data_saving_path>/<sample_id>_patches_hdf5/metadata.json
#     <data_saving_path>/<sample_id>_patches_hdf5/visualization/*.jpg|png
#     <data_saving_path>/logs/COMET_HDF5_patching_logs.csv          (all rows)
#     <data_saving_path>/logs/COMET_HDF5_patching_logs_completed.csv
#     <data_saving_path>/logs/COMET_HDF5_patching_logs_failed.csv
#     <data_saving_path>/logs/COMET_HDF5_patching_logs_running.csv  (appended live)
#
# Corrupted / unreadable slides are skipped and logged; processing continues.
# Each slide runs in its own child process, so even a hard crash inside the
# OpenSlide C library (segfault) only loses that one slide.
# =============================================================================

REQUIRED_CSV_COLUMNS = ("sample_id", "directory_name", "path")
LOG_COLUMNS = [
    "sample_id", "directory_name", "path",            # from the input CSV
    "status", "num_patches", "hdf5_path", "error",
    "slide_width", "slide_height", "level_count", "mpp_x", "mpp_y",
    "objective_power", "vendor", "seconds", "finished_at",
]
FAILED_STATUSES = {"missing_path", "missing_file", "corrupted", "error",
                   "crashed", "timeout"}


class WSIValidationError(Exception):
    """Raised when a slide file is missing, empty or cannot be read."""


def _clean_sample_id(value):
    """'7361', ' 7361 ', '7361.0' -> '7361' (Excel often adds '.0')."""
    s = str(value).strip()
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".")[0]
    return s


def read_comet_csv(csv_path):
    """Read the COMET list as strings (keeps IDs like '007361' intact)."""
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False,
                     encoding="utf-8-sig")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV {csv_path} is missing column(s) {missing}; "
                         f"found {list(df.columns)}")
    df = df[list(REQUIRED_CSV_COLUMNS)].copy()
    df["sample_id"] = df["sample_id"].map(_clean_sample_id)
    df["directory_name"] = df["directory_name"].astype(str).str.strip()
    df["path"] = df["path"].astype(str).str.strip()
    return df


def check_wsi_readable(wsi_path):
    """
    Quick integrity check before patching. Returns slide info, or raises
    WSIValidationError describing why the slide is unusable.

    Checks: file exists and is non-empty, OpenSlide can open it, dimensions
    are valid, and small regions at the lowest level and at the centre of
    level 0 can be decoded. (The full lowest-level read during tissue
    masking is a second, more thorough check.)
    """
    if not os.path.isfile(wsi_path):
        raise WSIValidationError("file not found")
    if os.path.getsize(wsi_path) == 0:
        raise WSIValidationError("file is empty (0 bytes)")

    try:
        slide = openslide.OpenSlide(wsi_path)
    except Exception as exc:
        raise WSIValidationError(f"OpenSlide cannot open file: "
                                 f"{type(exc).__name__}: {exc}")
    try:
        width, height = slide.dimensions
        if width <= 0 or height <= 0 or slide.level_count < 1:
            raise WSIValidationError(f"invalid dimensions {slide.dimensions}, "
                                     f"levels={slide.level_count}")

        low = slide.level_count - 1
        lw, lh = slide.level_dimensions[low]
        slide.read_region((0, 0), low, (max(1, min(lw, 512)), max(1, min(lh, 512))))
        slide.read_region((width // 2, height // 2), 0,
                          (max(1, min(256, width)), max(1, min(256, height))))

        props = slide.properties

        def _prop(key):
            v = props.get(key)
            return "" if v is None else str(v)

        return {
            "slide_width": int(width),
            "slide_height": int(height),
            "level_count": int(slide.level_count),
            "mpp_x": _prop(openslide.PROPERTY_NAME_MPP_X),
            "mpp_y": _prop(openslide.PROPERTY_NAME_MPP_Y),
            "objective_power": _prop(openslide.PROPERTY_NAME_OBJECTIVE_POWER),
            "vendor": _prop(openslide.PROPERTY_NAME_VENDOR),
        }
    except WSIValidationError:
        raise
    except Exception as exc:
        raise WSIValidationError(f"slide cannot be decoded: "
                                 f"{type(exc).__name__}: {exc}")
    finally:
        slide.close()


def hdf5_is_complete(h5_path):
    """True if a previous run finished writing this patch file."""
    if not os.path.isfile(h5_path):
        return False
    try:
        with h5py.File(h5_path, "r") as h5:
            return bool(h5.attrs.get("complete", False)) and "images" in h5
    except Exception:
        return False


def _process_one_comet_slide(sample_id, directory_name, wsi_path, out_dir,
                             batch_size, patch_size, tissue_threshold):
    """Validate one slide, then patch it into <out_dir>/<sample_id>.h5."""
    t0 = time.time()
    out_h5 = os.path.join(out_dir, f"{sample_id}.h5")
    tmp_h5 = out_h5 + ".partial"

    try:
        info = check_wsi_readable(wsi_path)
    except WSIValidationError as exc:
        status = "missing_file" if str(exc) == "file not found" else "corrupted"
        return {"status": status, "num_patches": 0, "hdf5_path": "",
                "error": str(exc), "seconds": round(time.time() - t0, 1)}

    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(tmp_h5):
        os.remove(tmp_h5)

    try:
        count = write_hdf5_batches(
            image_iter=wsi_patch_iterator(
                wsi_path, patch_size, tissue_threshold=tissue_threshold,
                vis_dir=os.path.join(out_dir, "visualization"),
            ),
            output_h5=tmp_h5,
            batch_size=batch_size,
            patch_size=patch_size,
            metadata={
                "case_id": sample_id,
                "sample_id": sample_id,
                "directory_name": directory_name,
                "source_type": "extracted_from_wsi",
                "source_wsi_files": [wsi_path],
                "tissue_threshold": float(tissue_threshold),
                **{k: v for k, v in info.items()},
            },
        )
        with h5py.File(tmp_h5, "a") as h5:
            h5.attrs["complete"] = True
            h5.attrs["created"] = datetime.now().isoformat(timespec="seconds")
        os.replace(tmp_h5, out_h5)      # only finished files get the final name
    except Exception as exc:
        # Typical for corrupted tiles: OpenSlideError during read_region.
        # After such an error the OpenSlide handle is unusable, so the slide
        # is skipped as a whole rather than tile by tile.
        if os.path.exists(tmp_h5):
            os.remove(tmp_h5)
        return {"status": "error", "num_patches": 0, "hdf5_path": "",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": round(time.time() - t0, 1), **info}

    result = {
        "status": "completed" if count > 0 else "empty",
        "num_patches": int(count),
        "hdf5_path": out_h5,
        "error": "" if count > 0 else "no patches passed the tissue threshold",
        "seconds": round(time.time() - t0, 1),
        **info,
    }
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as fp:
        json.dump({"sample_id": sample_id, "directory_name": directory_name,
                   "path": wsi_path, "patch_size": list(patch_size),
                   "batch_size": int(batch_size),
                   "tissue_threshold": float(tissue_threshold), **result},
                  fp, indent=4)
    return result


def _comet_slide_worker(job, result_json):
    """Child-process entry point: always tries to leave a result file."""
    try:
        res = _process_one_comet_slide(**job)
    except BaseException as exc:
        res = {"status": "error", "num_patches": 0, "hdf5_path": "",
               "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc()}
    tmp = result_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(res, fp)
    os.replace(tmp, result_json)


def _append_running_log(row, running_csv):
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(
        running_csv, mode="a", index=False,
        header=not os.path.exists(running_csv))


def save_comet_patches_from_csv_as_hdf5(
    csv_path,
    data_saving_path,
    batch_size=1024,
    patch_size=(224, 224),
    tissue_threshold=0.50,
    num_workers=4,
    slide_timeout_sec=None,
    skip_existing=True,
):
    """
    Patch every slide listed in the COMET CSV into its own HDF5 file.

    Parameters
    ----------
    csv_path : str
        CSV with columns sample_id, directory_name, path.
    data_saving_path : str
        Output root; one <sample_id>_patches_hdf5/ folder per slide, plus logs/.
    batch_size : int
        Patches buffered before each HDF5 write (per worker).
    patch_size : tuple
        (width, height), e.g. (224, 224) or (256, 256).
    tissue_threshold : float
        Minimum tissue fraction for a patch to be kept.
    num_workers : int
        Slides processed in parallel (one child process per slide).
    slide_timeout_sec : float or None
        Kill and skip a slide that takes longer than this (guards against
        slides that hang). None = no limit.
    skip_existing : bool
        Skip slides whose HDF5 already exists and is marked complete
        (lets you resume after a crash or a cluster time limit).

    Returns
    -------
    pandas.DataFrame
        Final log: sample_id, directory_name, path + status details.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if isinstance(patch_size, int):
        patch_size = (patch_size, patch_size)
    patch_size = tuple(int(v) for v in patch_size)
    if len(patch_size) != 2 or min(patch_size) < 1:
        raise ValueError("patch_size must contain positive (width, height).")
    num_workers = max(1, int(num_workers))

    data_saving_path = os.path.abspath(data_saving_path)
    log_dir = os.path.join(data_saving_path, "logs")
    status_dir = os.path.join(log_dir, "slide_status")
    os.makedirs(status_dir, exist_ok=True)
    running_csv = os.path.join(log_dir, "COMET_HDF5_patching_logs_running.csv")

    df = read_comet_csv(csv_path)
    print(f"Read {len(df)} rows from {csv_path}")
    print(f"Saving to {data_saving_path}  |  patch_size={patch_size}, "
          f"batch_size={batch_size}, workers={num_workers}")

    rows_done = []      # final log rows
    jobs = []           # slides to process
    seen = {}           # sample_id -> path

    def base_row(i, r):
        return {"_csv_row": i, "sample_id": r["sample_id"],
                "directory_name": r["directory_name"], "path": r["path"]}

    def finish(row):
        row["finished_at"] = datetime.now().isoformat(timespec="seconds")
        rows_done.append(row)
        _append_running_log(row, running_csv)
        n_ok = sum(x["status"] in ("completed", "skipped_existing") for x in rows_done)
        print(f"[{len(rows_done)}/{len(df)}] {row['sample_id']}: {row['status']}"
              f"{' - ' + str(row.get('error')) if row.get('error') else ''}"
              f"  (ok so far: {n_ok})")

    # ---- plan: validate rows, detect duplicates, resume ----
    for i, (_, r) in enumerate(df.iterrows()):
        row = base_row(i, r)
        sid = row["sample_id"]
        if not sid or not row["path"]:
            finish({**row, "status": "missing_path", "num_patches": 0,
                    "hdf5_path": "", "error": "empty sample_id or path in CSV"})
            continue

        case_id = sid
        if sid in seen:
            if os.path.abspath(seen[sid]) == os.path.abspath(row["path"]):
                finish({**row, "status": "duplicate", "num_patches": 0,
                        "hdf5_path": "", "error": "duplicate row (same sample_id and path)"})
                continue
            k = 2
            while f"{sid}_dup{k}" in seen:
                k += 1
            case_id = f"{sid}_dup{k}"
            print(f"[WARNING] sample_id {sid} appears with a different path; "
                  f"saving this one as {case_id}")
        seen[case_id] = row["path"]

        out_dir = os.path.join(data_saving_path, f"{case_id}_patches_hdf5")
        out_h5 = os.path.join(out_dir, f"{case_id}.h5")
        if skip_existing and hdf5_is_complete(out_h5):
            with h5py.File(out_h5, "r") as h5:
                n = int(h5["images"].shape[0])
            finish({**row, "status": "skipped_existing", "num_patches": n,
                    "hdf5_path": out_h5, "error": ""})
            continue

        jobs.append((row, {
            "sample_id": case_id, "directory_name": row["directory_name"],
            "wsi_path": row["path"], "out_dir": out_dir,
            "batch_size": int(batch_size), "patch_size": patch_size,
            "tissue_threshold": float(tissue_threshold),
        }))

    print(f"{len(jobs)} slide(s) to process, {len(rows_done)} already resolved.")

    # ---- run: one child process per slide, at most num_workers at a time ----
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() \
        else mp.get_context("spawn")
    pending = list(jobs)
    running = {}        # pid -> (process, row, job, start_time, result_json)

    def collect(proc, row, job, result_json, timed_out=False):
        tmp_h5 = os.path.join(job["out_dir"], f"{job['sample_id']}.h5.partial")
        if timed_out:
            res = {"status": "timeout", "num_patches": 0, "hdf5_path": "",
                   "error": f"exceeded {slide_timeout_sec}s; process killed"}
        elif os.path.exists(result_json):
            with open(result_json, encoding="utf-8") as fp:
                res = json.load(fp)
            os.remove(result_json)
        else:
            code = proc.exitcode
            sig = f" (signal {-code})" if code is not None and code < 0 else ""
            res = {"status": "crashed", "num_patches": 0, "hdf5_path": "",
                   "error": f"worker exited with code {code}{sig}; "
                            f"slide is likely corrupted"}
        if res["status"] in ("timeout", "crashed") and os.path.exists(tmp_h5):
            os.remove(tmp_h5)
        res.pop("traceback", None)
        finish({**row, **{k: res.get(k, "") for k in LOG_COLUMNS if k not in row}})

    try:
        while pending or running:
            while pending and len(running) < num_workers:
                row, job = pending.pop(0)
                result_json = os.path.join(status_dir, f"{job['sample_id']}.json")
                if os.path.exists(result_json):
                    os.remove(result_json)
                proc = ctx.Process(target=_comet_slide_worker,
                                   args=(job, result_json), daemon=False)
                proc.start()
                running[proc.pid] = (proc, row, job, time.time(), result_json)
                print(f"  started {job['sample_id']}  ({job['wsi_path']})")

            for pid, (proc, row, job, t0, result_json) in list(running.items()):
                if not proc.is_alive():
                    proc.join()
                    collect(proc, row, job, result_json)
                    del running[pid]
                elif slide_timeout_sec and time.time() - t0 > slide_timeout_sec:
                    proc.terminate()
                    proc.join(10)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
                    collect(proc, row, job, result_json, timed_out=True)
                    del running[pid]
            time.sleep(0.5)
    finally:
        for proc, *_ in running.values():      # e.g. on Ctrl-C
            if proc.is_alive():
                proc.terminate()

    # ---- final logs (CSV order preserved) ----
    log_df = (pd.DataFrame(rows_done, columns=["_csv_row"] + LOG_COLUMNS)
                .sort_values("_csv_row", kind="stable")
                .drop(columns="_csv_row")
                .reset_index(drop=True))

    all_csv = os.path.join(log_dir, "COMET_HDF5_patching_logs.csv")
    ok_csv = os.path.join(log_dir, "COMET_HDF5_patching_logs_completed.csv")
    bad_csv = os.path.join(log_dir, "COMET_HDF5_patching_logs_failed.csv")
    log_df.to_csv(all_csv, index=False)
    log_df[log_df["status"].isin(["completed", "skipped_existing"])].to_csv(ok_csv, index=False)
    log_df[log_df["status"].isin(FAILED_STATUSES)].to_csv(bad_csv, index=False)

    print(f"\nLogs saved:\n  {all_csv}\n  {ok_csv}\n  {bad_csv}")
    print("\nStatus summary:")
    print(log_df["status"].value_counts().to_string())
    print("Total patches:", int(pd.to_numeric(log_df["num_patches"], errors="coerce").fillna(0).sum()))
    return log_df


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # Edit these paths and settings for your environment.

    csv_path = ("/Path_to_the_csv/example.csv")
    data_saving_path = "/Saving_path"
    os.makedirs(data_saving_path, exist_ok=True)

    patch_size = (224, 224)     # (width, height); use (256, 256) if needed
    batch_size = 2028           # patches buffered per HDF5 write, per worker
    tissue_threshold = 0.50
    num_workers = 8             # slides processed in parallel
    slide_timeout_sec = None    # e.g. 4 * 3600 to skip slides that hang

    log_df = save_comet_patches_from_csv_as_hdf5(
        csv_path=csv_path,
        data_saving_path=data_saving_path,
        batch_size=batch_size,
        patch_size=patch_size,
        tissue_threshold=tissue_threshold,
        num_workers=num_workers,
        slide_timeout_sec=slide_timeout_sec,
        skip_existing=True,
    )
