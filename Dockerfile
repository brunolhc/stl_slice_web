FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY stl_slicer.py app.py ./
COPY templates ./templates

# Render injeta a variável PORT (padrão 10000). 1 worker + threads = menos RAM (plano free: 512 MB).
CMD gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 120
