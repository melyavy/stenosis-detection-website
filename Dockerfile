FROM python:3.11-slim

# Library sistem yang dibutuhkan OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces menjalankan container sebagai user non-root (UID 1000)
RUN useradd -m -u 1000 user && mkdir -p /home/user/app && chown user:user /home/user/app
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# PyTorch versi CPU-only (jauh lebih kecil dari versi default)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn huggingface_hub

COPY --chown=user . .

# Unduh best_model.pth dari repo Model (privat) di Hugging Face saat build.
# MODEL_REPO = Variable di Settings Space, HF_TOKEN = Secret di Settings Space.
ARG MODEL_REPO
RUN --mount=type=secret,id=HF_TOKEN,mode=0444,required=false python download_model.py

EXPOSE 7860
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "300", "-b", "0.0.0.0:7860", "app:app"]
