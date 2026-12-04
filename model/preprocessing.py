"""
Preprocessing inferensi. Harus identik dengan pipeline training:
  1. Baca grayscale
  2. Hapus black border (crop)
  3. CLAHE   (clip 2.0 jika > 512 px, selain itu 7.0; tile 8x8)
  4. Resize 600 x 600
  5. FastNLM denoising (h=10, template 7, search 21)
"""
import cv2
import numpy as np

# Black border
BORDER_RATIO = 0.5
BORDER_LIMIT = 0.25

# CLAHE
CLAHE_CLIP_LARGE = 2.0
CLAHE_CLIP_SMALL = 7.0
CLAHE_TILE_GRID = (8, 8)

# Resize
TARGET_SIZE = 600

# FastNLM
DENOISE_H = 10
TEMPLATE_WINDOW = 7
SEARCH_WINDOW = 21


def remove_black_border(img):
    """Return (cropped, left, top) - logika sama dengan script training."""
    height, width = img.shape

    threshold = np.median(img) * BORDER_RATIO
    dark_mask = img < threshold

    row_dark = dark_mask.mean(axis=1)
    col_dark = dark_mask.mean(axis=0)

    top = 0
    for i in range(height):
        if row_dark[i] <= BORDER_LIMIT:
            top = i
            break

    bottom = height
    for i in range(height - 1, -1, -1):
        if row_dark[i] <= BORDER_LIMIT:
            bottom = i + 1
            break

    left = 0
    for i in range(width):
        if col_dark[i] <= BORDER_LIMIT:
            left = i
            break

    right = width
    for i in range(width - 1, -1, -1):
        if col_dark[i] <= BORDER_LIMIT:
            right = i + 1
            break

    cropped = img[top:bottom, left:right]

    # Pengaman: kalau hasil crop kosong, pakai gambar utuh
    if cropped.size == 0:
        return img, 0, 0

    return cropped, left, top


def apply_clahe(img):
    h, w = img.shape[:2]
    clip = CLAHE_CLIP_LARGE if (h > 512 or w > 512) else CLAHE_CLIP_SMALL
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(img)


def preprocess(img_gray):
    """
    img_gray: ndarray uint8 (H, W)
    Return: (processed 600x600 uint8, meta)
    meta dipakai untuk memetakan bounding box kembali ke citra asli.
    """
    cropped, left, top = remove_black_border(img_gray)
    crop_h, crop_w = cropped.shape

    enhanced = apply_clahe(cropped)
    resized = cv2.resize(enhanced, (TARGET_SIZE, TARGET_SIZE))
    denoised = cv2.fastNlMeansDenoising(
        resized, None,
        h=DENOISE_H,
        templateWindowSize=TEMPLATE_WINDOW,
        searchWindowSize=SEARCH_WINDOW,
    )

    meta = {'left': left, 'top': top, 'crop_w': crop_w, 'crop_h': crop_h}
    return denoised, meta


def map_box_to_original(box, meta, orig_w, orig_h):
    """
    Box (x1, y1, x2, y2) pada citra 600x600  ->  koordinat citra asli.
    Urutan terbalik dari preprocessing: un-resize, lalu tambah offset crop.
    """
    x1, y1, x2, y2 = box
    sx = meta['crop_w'] / TARGET_SIZE
    sy = meta['crop_h'] / TARGET_SIZE

    x1 = int(round(x1 * sx + meta['left']))
    x2 = int(round(x2 * sx + meta['left']))
    y1 = int(round(y1 * sy + meta['top']))
    y2 = int(round(y2 * sy + meta['top']))

    x1, x2 = max(0, min(x1, orig_w)), max(0, min(x2, orig_w))
    y1, y2 = max(0, min(y1, orig_h)), max(0, min(y2, orig_h))
    return x1, y1, x2, y2
