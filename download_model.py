"""Mengunduh best_model.pth dari repo Model di Hugging Face ke folder model/ (dipanggil saat build)."""
import os
from huggingface_hub import hf_hub_download

repo_id = os.environ.get('MODEL_REPO')
if not repo_id:
    raise SystemExit('MODEL_REPO belum diisi. Tambahkan Variable MODEL_REPO di Settings Space '
                     '(contoh: usernamemu/stenosis-model).')

token = None
secret_file = '/run/secrets/HF_TOKEN'
if os.path.exists(secret_file):
    token = open(secret_file).read().strip() or None

path = hf_hub_download(repo_id=repo_id, filename='best_model.pth', local_dir='model', token=token)
print('Model terunduh ke:', path, f'({os.path.getsize(path) / 1e6:.0f} MB)')
