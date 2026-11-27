FROM python:3.13-slim

RUN pip install --no-cache-dir ai-edge-litert==2.3.0 numpy==2.5.3 tzdata==2026.6 aiohttp==3.14.5

WORKDIR /app
COPY app/ /app/

ENV PYTHONUNBUFFERED=1
EXPOSE 5055 8080
CMD ["python", "barkcounter.py"]
