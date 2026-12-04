import os
import re
import secrets
import threading
import time
from pathlib import Path

from flask import (Flask, render_template, request, jsonify, session,
                   send_from_directory, abort)

from jobs import JobStore
from model import predictor
from model.predictor import ModelError
from model.ima_utils import (ImaError, load_ima_frames, save_frames,
                             compute_ssim_scores, suggest_frames)

BASE_DIR = Path(__file__).resolve().parent
JOBS_DIR = BASE_DIR / 'jobs'            # outside static/: not reachable by direct URL


def load_secret_key():
    """Secret key from env, otherwise generated once and stored next to the app."""
    env = os.environ.get('FLASK_SECRET_KEY')
    if env:
        return env
    path = BASE_DIR / '.secret_key'
    if path.exists():
        return path.read_text().strip()
    key = secrets.token_hex(32)
    path.write_text(key)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return key


app = Flask(__name__)
app.secret_key = load_secret_key()
app.config.update(
    MAX_CONTENT_LENGTH=500 * 1024 * 1024,          # multi-frame .ima files can be large
    PERMANENT_SESSION_LIFETIME=6 * 60 * 60,        # same as file retention
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=os.environ.get('SESSION_COOKIE_SECURE') == '1',   # set to 1 behind HTTPS
)

store = JobStore(JOBS_DIR)
store.start_cleanup_thread()                       # auto-delete files older than 6 hours

IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png'}
IMA_EXTENSIONS = {'ima'}
RETENTION_HOURS = 6

# Shown on the About page. Values come from the training notebook's test-set evaluation.
MODEL_INFO = {
    'version': 'v1.0',
    'architecture': 'Faster R-CNN ResNet50-FPN V2 + CBAM in Each Layer Groups (4 backbone stages)',
    'best_epoch': 47,
    'input': '600 x 600 grayscale (replicated to 3 channels)',
    'classes': 'Stenosis (single class) + background',
    'dataset': {'train': 3125, 'validation': 391, 'test': 390},
    'metrics': [
        ('Precision', '86.2%', 'IoU ≥ 0.5, confidence ≥ 0.5'),
        ('Recall', '89.9%', 'IoU ≥ 0.5, confidence ≥ 0.5'),
        ('F1-score', '88%', 'IoU ≥ 0.5, confidence ≥ 0.5'),
        ('mAP@0.5', '89.7%', 'COCO-style average precision'),
        ('mAP@[0.5:0.95]', '49.2%', 'Stricter localisation'),
    ],
    'test_counts': {'tp': 602, 'fp': 95, 'fn': 68},
    'precision': '86.2%',
    'recall': '89.9%',
}


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def get_extension(filename):
    return filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''


def remember_job(job_id):
    jobs = session.get('jobs', [])
    jobs.append(job_id)
    session['jobs'] = jobs[-20:]
    session.permanent = True


def owned_path(job_id):
    """Folder of a job, only if it exists AND belongs to this browser session."""
    if job_id not in session.get('jobs', []):
        return None
    return store.path(job_id)


def error_page(message, code=404):
    return render_template('error.html', message=message), code


def start_thread(target, *args):
    threading.Thread(target=target, args=args, daemon=True).start()


# ----------------------------------------------------------------------
# background jobs (progress is written to status.json and polled by the browser)
# ----------------------------------------------------------------------
def run_detection_job(job_id, image_rel, frame_info=None):
    """Run the model on one image of the job and write result.json."""
    jp = store.path(job_id)
    if jp is None:
        return

    def cb(stage, pct):
        store.set_status(job_id, 'processing', stage, pct)

    try:
        out = predictor.detect(str(jp / image_rel), progress_cb=cb)
        store.write_json(job_id, 'result.json', {
            'image': image_rel,
            'width': out['width'],
            'height': out['height'],
            'detections': out['detections'],
            'frame': frame_info,
        })
        store.set_status(job_id, 'done', 'Done', 100, redirect=f'/result/{job_id}')

    except (ModelError, FileNotFoundError, ValueError) as e:
        store.set_status(job_id, 'error', 'Failed', 0, error=str(e))
    except Exception:
        app.logger.exception('Detection failed')
        store.set_status(job_id, 'error', 'Failed', 0,
                         error='Something went wrong while processing the image. '
                               'Please check the file and try again.')


def frame_details(job_id, frame):
    meta = store.read_json(job_id, 'meta.json') or {}
    scores = meta.get('ssim', [])
    suggested = [s['frame'] for s in meta.get('suggested', [])]
    return {
        'n_frames': meta.get('n_frames'),
        'frame': frame,
        'ssim': scores[frame - 1] if 0 < frame <= len(scores) else None,
        'recommended': bool(suggested) and frame == suggested[0],
        'suggested': frame in suggested,
    }


def process_ima_job(job_id):
    """Read .ima -> extract frames -> SSIM -> suggestions (then the user picks a frame)."""
    jp = store.path(job_id)
    if jp is None:
        return

    last = {'pct': -1.0}

    def st(stage, pct):
        # kurangi tulis status: hanya bila naik >= 1% (ratusan frame = ratusan tulis file)
        if pct - last['pct'] >= 1 or pct >= 95:
            last['pct'] = pct
            store.set_status(job_id, 'processing', stage, pct)

    try:
        st('Reading IMA file', 5)
        frames = load_ima_frames(str(jp / 'input.ima'))
        n = len(frames)

        width, height = save_frames(
            frames, str(jp),
            progress_cb=lambda i, total: st(f'Extracting frames ({i}/{total})', 8 + 52 * i / total))

        os.remove(jp / 'input.ima')        # raw DICOM carries metadata; no longer needed

        if n == 1:                         # nothing to choose: detect straight away
            store.write_json(job_id, 'meta.json', {
                'n_frames': 1, 'width': width, 'height': height, 'ssim': [1.0], 'suggested': []})
            run_detection_job(job_id, 'frames/0001.png', frame_details(job_id, 1))
            return

        scores = compute_ssim_scores(
            frames,
            progress_cb=lambda i, total: st(f'Computing SSIM ({i}/{total})', 60 + 35 * i / total))
        del frames

        store.write_json(job_id, 'meta.json', {
            'n_frames': n, 'width': width, 'height': height,
            'ssim': [round(s, 4) for s in scores],
            'suggested': suggest_frames(scores),
        })
        store.set_status(job_id, 'done', 'Done', 100, redirect=f'/frames/{job_id}')

    except ImaError as e:
        store.set_status(job_id, 'error', 'Failed', 0, error=str(e))
    except Exception:
        app.logger.exception('IMA processing failed')
        store.set_status(job_id, 'error', 'Failed', 0,
                         error='The .ima file could not be processed. Please check the file and try again.')


# ----------------------------------------------------------------------
# pages
# ----------------------------------------------------------------------
@app.get('/')
def home():
    return render_template('home.html')


@app.get('/detect')
def detect_page():
    return render_template('detect.html', retention_hours=RETENTION_HOURS)


@app.get('/about')
def about():
    return render_template('about.html', info=MODEL_INFO, retention_hours=RETENTION_HOURS)


@app.get('/frames/<job_id>')
def frames_page(job_id):
    if owned_path(job_id) is None:
        return error_page('This session has expired or does not exist. '
                          f'Uploaded files are deleted automatically {RETENTION_HOURS} hours after upload.')
    meta = store.read_json(job_id, 'meta.json')
    if meta is None:
        return error_page('The frames of this file are not ready yet. Please start again from the detection page.')

    data = {
        'jobId': job_id,
        'n': meta['n_frames'],
        'ssim': meta['ssim'],
        'suggested': meta['suggested'],
        'previewBase': f'/files/{job_id}/preview/',
    }
    return render_template('frames.html', job_id=job_id, meta=meta, data=data,
                           expires_at=store.expires_at(job_id))


@app.get('/result/<job_id>')
def result_page(job_id):
    if owned_path(job_id) is None:
        return error_page('This session has expired or does not exist. '
                          f'Uploaded files are deleted automatically {RETENTION_HOURS} hours after upload.')
    result = store.read_json(job_id, 'result.json')
    if result is None:
        return error_page('No result available yet for this upload.')

    data = {
        'imageUrl': f"/files/{job_id}/{result['image']}",
        'width': result['width'],
        'height': result['height'],
        'detections': result['detections'],
        'frame': result.get('frame'),
        'defaultThreshold': predictor.CONF_THRESHOLD,
        'minScore': predictor.MIN_SCORE,
        'expiresAt': store.expires_at(job_id),
        'framesUrl': f'/frames/{job_id}' if result.get('frame') and result['frame'].get('n_frames', 1) > 1 else None,
        'model': f"{MODEL_INFO['architecture']} ({MODEL_INFO['version']})",
        'precision': MODEL_INFO['precision'],
        'recall': MODEL_INFO['recall'],
    }
    return render_template('result.html', data=data, info=MODEL_INFO)


# ----------------------------------------------------------------------
# API used by the progress bar
# ----------------------------------------------------------------------
@app.post('/upload')
def upload():
    store.cleanup()

    file = request.files.get('image')
    if file is None or file.filename == '':
        return jsonify(error='Please choose an image file first.'), 400

    ext = get_extension(file.filename)
    if ext not in IMAGE_EXTENSIONS | IMA_EXTENSIONS:
        return jsonify(error='File format must be JPG, JPEG, PNG, or IMA.'), 400

    is_ima = ext in IMA_EXTENSIONS
    job_id = store.create('ima' if is_ima else 'image')
    jp = store.path(job_id)
    file.save(jp / f'input.{ext}')          # fixed name: the original file name is never stored
    remember_job(job_id)

    store.set_status(job_id, 'processing', 'Queued', 0)
    if is_ima:
        start_thread(process_ima_job, job_id)
    else:
        start_thread(run_detection_job, job_id, f'input.{ext}', None)

    return jsonify(job_id=job_id)


@app.get('/status/<job_id>')
def status(job_id):
    if owned_path(job_id) is None:
        return jsonify(error='Job not found or expired.'), 404
    data = store.get_status(job_id)
    if data is None:
        return jsonify(state='processing', stage='Queued', percent=0)
    resp = jsonify(data)
    resp.headers['Cache-Control'] = 'no-store'
    return resp


@app.post('/run/<job_id>')
def run(job_id):
    """Start detection on the frame chosen by the user (.ima uploads only)."""
    if owned_path(job_id) is None:
        return jsonify(error='Job not found or expired.'), 404

    meta = store.read_json(job_id, 'meta.json')
    if meta is None:
        return jsonify(error='Frames are not ready yet.'), 409

    body = request.get_json(silent=True) or {}
    try:
        frame = int(body.get('frame'))
    except (TypeError, ValueError):
        return jsonify(error='Please enter a valid frame number.'), 400

    if not 1 <= frame <= meta['n_frames']:
        return jsonify(error=f"Frame number out of range. This file has {meta['n_frames']} frames "
                             f"(valid: 1 - {meta['n_frames']})."), 400

    current = store.get_status(job_id)
    if current and current.get('state') == 'processing' and current.get('stage') != 'Done':
        # a previous run is still going (the .ima conversion itself finishes with state=done)
        return jsonify(error='Detection is already running for this file.'), 409

    store.set_status(job_id, 'processing', 'Queued', 0)
    start_thread(run_detection_job, job_id, f'frames/{frame:04d}.png', frame_details(job_id, frame))
    return jsonify(ok=True)


FILE_RE = re.compile(r'^(input\.(jpg|jpeg|png)|frames/\d{4}\.png|preview/\d{4}\.jpg)$')


@app.get('/files/<job_id>/<path:name>')
def job_file(job_id, name):
    """Serve a job's image only to the browser session that uploaded it."""
    jp = owned_path(job_id)
    if jp is None or not FILE_RE.match(name):
        abort(404)
    resp = send_from_directory(jp, name)
    resp.headers['Cache-Control'] = 'private, max-age=3600'
    return resp


# ----------------------------------------------------------------------
# misc
# ----------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_):
    return jsonify(error='File is too large (maximum 500 MB).'), 413


@app.errorhandler(404)
def not_found(_):
    return error_page('Page not found.')


@app.after_request
def security_headers(resp):
    resp.headers['X-Content-Type-Options'] = 'nosniff'
    resp.headers['Referrer-Policy'] = 'no-referrer'
    return resp


if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG', '0') == '1', threaded=True)
