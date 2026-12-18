FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 AGRIVISION_THREADS=1 AGRIVISION_STORAGE=/data/agrivision AGRIVISION_MODEL=/data/model
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install -r backend/requirements.txt \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu torchvision==0.22.1+cpu
COPY backend/app /app/backend/app
COPY knowledge_base /app/knowledge_base
CMD ["sh", "-c", "exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
