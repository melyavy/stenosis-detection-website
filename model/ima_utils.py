import os

import cv2
import numpy as np
import pydicom
from skimage.metrics import structural_similarity as ssim


class ImaError(Exception):
    """Error whose message is safe to show to the user."""


def load_ima_frames(ima_path):
    """
    Read an .ima (DICOM) file and return all frames as uint8.
    Output shape: (n_frames, H, W) for grayscale, (n_frames, H, W, 3) for RGB.
    Normalisation is GLOBAL (all frames together) so brightness stays consistent
    between frames, which matters for SSIM.
    """
    try:
        ds = pydicom.dcmread(ima_path, force=True)
        pixels = ds.pixel_array
    except Exception as e:
        raise ImaError(f'The .ima file could not be read: {e}')

    samples = int(getattr(ds, 'SamplesPerPixel', 1))

    if samples == 1 and pixels.ndim == 2:
        pixels = pixels[np.newaxis, ...]
    elif samples == 3 and pixels.ndim == 3:
        pixels = pixels[np.newaxis, ...]

    slope = float(getattr(ds, 'RescaleSlope', 1))
    intercept = float(getattr(ds, 'RescaleIntercept', 0))

    lo, hi = float(pixels.min()), float(pixels.max())
    a, b = lo * slope + intercept, hi * slope + intercept
    vmin, vmax = min(a, b), max(a, b)
    span = vmax - vmin

    invert = getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1'

    out = np.zeros(pixels.shape, dtype=np.uint8)
    if span > 0:
        for i in range(pixels.shape[0]):          # per frame: hemat memori
            f = pixels[i].astype(np.float32) * slope + intercept
            f = (f - vmin) / span * 255.0
            if invert:
                f = 255.0 - f
            out[i] = np.clip(f, 0, 255).astype(np.uint8)
    return out


def _to_gray_small(frame, max_side=256):
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    h, w = frame.shape
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    return frame


def compute_ssim_scores(frames, progress_cb=None):
    """
    SSIM of every frame against frame 1. scores[0] == 1.0.
    Computed on a downscaled copy (max 256 px) for speed.
    """
    n = len(frames)
    ref = _to_gray_small(frames[0])
    scores = [1.0]
    for i in range(1, n):
        scores.append(float(ssim(ref, _to_gray_small(frames[i]), data_range=255)))
        if progress_cb:
            progress_cb(i + 1, n)
    return scores


def suggest_frames(scores, k=5, min_gap=3):
    """
    Suggest up to k frames with the LOWEST SSIM vs frame 1 (= most different).
    Neighbouring frames are near-duplicates, so a candidate must be at least
    `min_gap` frames away from those already picked.
    Returns [{'frame': 1-based, 'ssim': float}] ordered best first.
    """
    n = len(scores)
    if n < 2:
        return []

    order = sorted(range(1, n), key=lambda i: scores[i])
    picked = []
    for i in order:
        if all(abs(i - j) >= min_gap for j in picked):
            picked.append(i)
        if len(picked) == k:
            break

    return [{'frame': i + 1, 'ssim': round(scores[i], 4)} for i in picked]


def save_frames(frames, job_dir, progress_cb=None):
    """
    Save every frame as PNG (full resolution, used for detection) and as a
    small JPG preview (used by the frame-selection page).
    Files: frames/0001.png ... , preview/0001.jpg ...
    """
    frames_dir = os.path.join(job_dir, 'frames')
    preview_dir = os.path.join(job_dir, 'preview')
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    n = len(frames)
    for i, frame in enumerate(frames, start=1):
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if frame.ndim == 3 else frame
        cv2.imwrite(os.path.join(frames_dir, f'{i:04d}.png'), bgr,
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])   # lebih cepat, file sedikit lebih besar

        h, w = bgr.shape[:2]
        scale = 512 / max(h, w)
        small = cv2.resize(bgr, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        cv2.imwrite(os.path.join(preview_dir, f'{i:04d}.jpg'), small,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])

        if progress_cb:
            progress_cb(i, n)

    h, w = frames[0].shape[:2]
    return w, h
