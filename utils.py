# utils.py
import os
import io
from typing import Optional, Tuple, List
import numpy as np
import cv2
from PIL import Image
import matplotlib.colors as mcolors
import difflib

# --- Existing helpers (image IO, ensure_bgr, colorize via caffe kept out of utils) ---
def pil_file_to_bgr(file_bytes) -> np.ndarray:
    pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    arr = np.array(pil)
    bgr = arr[:, :, ::-1].copy()
    return bgr

def ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img is None:
        return None
    if isinstance(img, np.ndarray):
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3 and img.shape[2] == 3:
            return img.copy()
    raise ValueError(f"Unsupported image array shape/type: {getattr(img, 'shape', type(img))}")

# --- AE (PyTorch) helpers: RGB <-> LAB tensor conversions and visualization ---
def prepare_L_tensor_from_pil(pil_img: Image.Image, target_size=(128,128)):
    """
    Convert a PIL RGB image to normalized L tensor (1,H,W) with range ~[0,1].
    Returns numpy array shape (1, H, W) float32.
    """
    from skimage.color import rgb2lab
    arr = np.asarray(pil_img.resize(target_size, Image.LANCZOS)).astype(np.float32) / 255.0
    lab = rgb2lab(arr)  # floats: L in [0,100], a/b in [-~110,~110]
    L = lab[:, :, 0] / 100.0
    return L.astype(np.float32)[None, ...]

def lab_tensors_to_rgb_list(L_tensor, ab_tensor, scale_ab=110.0) -> List[Image.Image]:
    """
    Convert batch L_tensor (N,1,H,W) and ab_tensor (N,2,H,W) to a list of PIL Images (RGB uint8).
    scale_ab: multiply ab by scale_ab to restore original range.
    """
    from skimage.color import lab2rgb
    L = L_tensor.copy()  # numpy
    ab = ab_tensor.copy()
    B, _, H, W = L.shape
    out_images = []
    for i in range(B):
        Li = L[i, 0]
        abi = ab[i].transpose(1, 2, 0)
        lab_img = np.zeros((H, W, 3), dtype=np.float32)
        lab_img[:, :, 0] = Li * 100.0
        lab_img[:, :, 1:] = abi * scale_ab
        rgb = np.clip(lab2rgb(lab_img), 0, 1)
        pil = Image.fromarray((rgb * 255).astype(np.uint8))
        out_images.append(pil)
    return out_images

# --- text->color helpers (same as before) ---
XKCD_KEYS = list(mcolors.XKCD_COLORS.keys())
ADJECTIVE_TRANSFORMS = {
    "dark": lambda rgb: rgb * 0.6,
    "deep": lambda rgb: rgb * 0.5,
    "light": lambda rgb: rgb * 0.85 + 0.15,
    "pale": lambda rgb: rgb * 0.85 + 0.15,
    "muted": lambda rgb: rgb * 0.7 + 0.15,
    "hazy": lambda rgb: rgb * 0.9 + 0.08,
    "glowing": lambda rgb: np.clip(rgb * 1.25, 0, 1),
    "warm": lambda rgb: np.clip(rgb * np.array([1.05, 1.02, 0.95]), 0, 1),
    "cool": lambda rgb: np.clip(rgb * np.array([0.9, 0.95, 1.05]), 0, 1),
    "bright": lambda rgb: np.clip(rgb * 1.3, 0, 1),
    "dull": lambda rgb: rgb * 0.6,
}
def color_from_text(text: str, fuzzy_cutoff: float = 0.6) -> Tuple[Optional[Tuple[int,int,int]], float, Optional[str]]:
    if not text or not text.strip():
        return None, 0.0, None
    raw = text.strip().lower()
    tokens = raw.split()
    adjectives = [t for t in tokens if t in ADJECTIVE_TRANSFORMS]
    core_words = [t for t in tokens if t not in ADJECTIVE_TRANSFORMS]
    core = " ".join(core_words).strip() or "gray"
    candidate_key = f"xkcd:{core}"
    if candidate_key in mcolors.XKCD_COLORS:
        hexv = mcolors.XKCD_COLORS[candidate_key]
        rgbf = np.array(mcolors.to_rgb(hexv))
        for adj in adjectives:
            rgbf = ADJECTIVE_TRANSFORMS.get(adj, lambda x: x)(rgbf)
        rgb = tuple((rgbf * 255).astype(int))
        return rgb, 1.0, candidate_key
    match = difflib.get_close_matches(candidate_key, XKCD_KEYS, n=1, cutoff=fuzzy_cutoff)
    if not match:
        names = [k.replace("xkcd:", "") for k in XKCD_KEYS]
        match2 = difflib.get_close_matches(core, names, n=1, cutoff=fuzzy_cutoff)
        if match2:
            matched_key = "xkcd:" + match2[0]
            match = [matched_key]
    if match:
        matched_key = match[0]
        hexv = mcolors.XKCD_COLORS[matched_key]
        rgbf = np.array(mcolors.to_rgb(hexv))
        for adj in adjectives:
            rgbf = ADJECTIVE_TRANSFORMS.get(adj, lambda x: x)(rgbf)
        confidence = difflib.SequenceMatcher(None, candidate_key, matched_key).ratio()
        rgb = tuple((np.clip(rgbf, 0, 1) * 255).astype(int))
        return rgb, float(confidence), matched_key
    base_colors = ["blue","green","red","yellow","pink","purple","brown","orange","gray","white","black","teal","turquoise"]
    for base in base_colors:
        if base in raw:
            key = f"xkcd:{base}"
            hexv = mcolors.XKCD_COLORS.get(key, "#808080")
            rgbf = np.array(mcolors.to_rgb(hexv))
            for adj in adjectives:
                rgbf = ADJECTIVE_TRANSFORMS.get(adj, lambda x: x)(rgbf)
            rgb = tuple((np.clip(rgbf, 0, 1) * 255).astype(int))
            return rgb, 0.4, key
    return None, 0.0, None

def apply_tint(img_bgr: np.ndarray, tint_rgb: Tuple[int,int,int], alpha: float) -> np.ndarray:
    if tint_rgb is None:
        return img_bgr
    tint_bgr = np.array(tint_rgb[::-1], dtype=np.float32)
    overlay = np.ones_like(img_bgr, dtype=np.float32) * tint_bgr
    result = cv2.addWeighted(img_bgr.astype(np.float32), 1.0 - alpha, overlay, alpha, 0)
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_bw_overlay(color_bgr: np.ndarray, orig_bgr: np.ndarray, alpha: float) -> np.ndarray:
    """
    Blend grayscale (from orig_bgr) over color_bgr using alpha in [0..1].
    - color_bgr: colorized image (uint8, BGR)
    - orig_bgr: original input image (uint8, BGR) — used to compute grayscale
    - alpha: intensity of BW overlay (0.0 = none, 1.0 = full grayscale)
    Returns BGR uint8 blended image.
    """
    if alpha <= 0.0:
        return color_bgr
    if alpha >= 1.0:
        gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return gray_rgb
    # compute grayscale from original and convert to BGR
    gray = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR).astype(np.float32)
    color = color_bgr.astype(np.float32)
    blended = cv2.addWeighted(gray_bgr, alpha, color, 1.0 - alpha, 0.0)
    return np.clip(blended, 0, 255).astype("uint8")
