"""
Penyimpanan job sementara.

Setiap unggahan mendapat satu folder di JOBS_DIR (di LUAR folder static, sehingga
tidak bisa dibuka langsung lewat URL). Folder dihapus otomatis setelah
MAX_AGE_SECONDS (default 6 jam) sejak dibuat.
"""
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

MAX_AGE_SECONDS = 6 * 60 * 60        # 6 jam
CLEANUP_INTERVAL = 10 * 60           # cek tiap 10 menit

_ID_RE = re.compile(r'^[0-9a-f]{16}$')


class JobStore:

    def __init__(self, root, max_age=MAX_AGE_SECONDS):
        self.root = Path(root)
        self.max_age = max_age
        self.root.mkdir(parents=True, exist_ok=True)
        self._thread = None

    # ---- siklus hidup ------------------------------------------------
    def create(self, kind):
        job_id = uuid.uuid4().hex[:16]
        path = self.root / job_id
        path.mkdir(parents=True)
        self.write_json(job_id, 'job.json', {'created': time.time(), 'kind': kind})
        return job_id

    def path(self, job_id):
        """Path folder job, atau None jika id tidak valid / sudah dihapus."""
        if not isinstance(job_id, str) or not _ID_RE.match(job_id):
            return None
        p = self.root / job_id
        return p if p.is_dir() else None

    def created_at(self, job_id):
        info = self.read_json(job_id, 'job.json')
        if info and 'created' in info:
            return float(info['created'])
        p = self.path(job_id)
        return p.stat().st_mtime if p else None

    def expires_at(self, job_id):
        created = self.created_at(job_id)
        return None if created is None else created + self.max_age

    # ---- JSON helper (penulisan atomik) -----------------------------
    def write_json(self, job_id, name, data):
        p = self.path(job_id)
        if p is None:
            return False
        # nama tmp unik per thread: dua thread tidak saling menimpa
        tmp = p / f'{name}.{threading.get_ident()}.tmp'
        with open(tmp, 'w') as f:
            json.dump(data, f)
        # Di Windows os.replace gagal (PermissionError) selama file tujuan sedang
        # dibaca browser lewat /status. Coba lagi beberapa kali, bukan langsung error.
        for attempt in range(20):
            try:
                os.replace(tmp, p / name)
                return True
            except PermissionError:
                time.sleep(0.05)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False

    def read_json(self, job_id, name):
        p = self.path(job_id)
        if p is None or not (p / name).exists():
            return None
        try:
            with open(p / name) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    # ---- status proses (dibaca oleh progress bar) -------------------
    def set_status(self, job_id, state, stage, percent, **extra):
        data = {'state': state, 'stage': stage, 'percent': round(float(percent), 1)}
        data.update(extra)
        try:
            self.write_json(job_id, 'status.json', data)
        except Exception:
            pass        # gagal menulis status tidak boleh menghentikan proses utama

    def get_status(self, job_id):
        return self.read_json(job_id, 'status.json')

    # ---- penghapusan otomatis ---------------------------------------
    def cleanup(self):
        now = time.time()
        removed = 0
        for child in self.root.iterdir():
            if not child.is_dir():
                continue
            created = self.created_at(child.name)
            if created is None:
                created = child.stat().st_mtime
            if now - created > self.max_age:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed

    def start_cleanup_thread(self, interval=CLEANUP_INTERVAL):
        if self._thread is not None:
            return

        def loop():
            while True:
                try:
                    self.cleanup()
                except Exception:
                    pass
                time.sleep(interval)

        self._thread = threading.Thread(target=loop, daemon=True, name='job-cleanup')
        self._thread.start()
