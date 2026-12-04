import os
import threading

import cv2
import numpy as np
import torch

from model.architecture import build_model, MODEL_CONFIG
from model.preprocessing import preprocess, map_box_to_original

MODEL_PATH = os.environ.get(
    'STENOSIS_MODEL_PATH',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_model.pth'),
)
NUM_CLASSES = 2            # background + stenosis
STENOSIS_LABEL = 1
CONF_THRESHOLD = 0.5       # default display threshold (slider default)
MIN_SCORE = 0.05           # lowest score returned (same as box_score_thresh in training)

_model = None
_device = None
_infer_lock = threading.Lock()


class ModelError(Exception):
    """Model loading error; the message is safe to show to the user."""


def get_model():
    """Load the model once (on first detection) and reuse it."""
    global _model, _device
    if _model is not None:
        return _model, _device

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f'Model file not found: {MODEL_PATH}. '
            f'Place best_model.pth in the model/ folder.'
        )

    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # weights_only=False because the checkpoint also stores config/class_names
    checkpoint = torch.load(MODEL_PATH, map_location=_device, weights_only=False)

    # Use the model configuration stored in the checkpoint when available
    config = checkpoint.get('config', {}).get('model', MODEL_CONFIG) \
        if isinstance(checkpoint, dict) else MODEL_CONFIG

    model = build_model(NUM_CLASSES, config)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f'[ModelError] {e}')
        raise ModelError(
            'The weights in best_model.pth do not match the model architecture '
            '(Faster R-CNN ResNet50-FPN V2 + CBAM). Make sure the file comes from the same '
            'training notebook. See the server log for details.'
        )

    _model = model.to(_device).eval()
    return _model, _device


def is_loaded():
    return _model is not None


def torch_infer(img_600_gray):
    """
    img_600_gray: uint8 (600, 600) preprocessed image.
    Returns every detection with score >= MIN_SCORE as ((x1, y1, x2, y2), score)
    in 600x600 coordinates. The display threshold is applied later (result page slider).
    """
    model, device = get_model()

    # Training used PIL .convert("RGB") + TF.to_tensor: grayscale replicated
    # to 3 channels, scaled to 0-1.
    rgb = np.stack([img_600_gray] * 3, axis=-1)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(device)

    with _infer_lock, torch.no_grad():
        out = model([tensor])[0]

    results = []
    for box, score, label in zip(out['boxes'].cpu().numpy(),
                                 out['scores'].cpu().numpy(),
                                 out['labels'].cpu().numpy()):
        if float(score) >= MIN_SCORE and int(label) == STENOSIS_LABEL:
            results.append((tuple(float(v) for v in box), float(score)))
    return results


def detect(image_path, infer_fn=None, progress_cb=None):
    """
    Full pipeline for one image.
    Returns {'width', 'height', 'detections': [{'box': [x1,y1,x2,y2], 'score'}]}
    with boxes in ORIGINAL image coordinates, sorted by score (high to low).
    progress_cb(stage_text, percent) is optional.
    """
    cb = progress_cb or (lambda stage, pct: None)

    img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise ValueError('The image could not be read.')
    orig_h, orig_w = img_gray.shape

    cb('Preprocessing image', 10)
    processed, meta = preprocess(img_gray)

    if infer_fn is None:
        if not is_loaded():
            cb('Loading model (first run only)', 20)
            get_model()
        infer_fn = torch_infer

    cb('Running detection model', 45)
    raw = infer_fn(processed)

    cb('Finalizing', 90)
    detections = []
    for box, score in raw:
        x1, y1, x2, y2 = map_box_to_original(box, meta, orig_w, orig_h)
        if x2 > x1 and y2 > y1:
            detections.append({'box': [x1, y1, x2, y2], 'score': round(float(score), 4)})

    detections.sort(key=lambda d: d['score'], reverse=True)
    return {'width': orig_w, 'height': orig_h, 'detections': detections}
