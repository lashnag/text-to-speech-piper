FROM python:3.10-slim

WORKDIR /tts

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        wget \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . /tts

# Модели скачаются сюда при первом запросе (или при preload на старте)
RUN mkdir -p /tts/models

CMD ["uvicorn", "main:server", "--host", "0.0.0.0", "--port", "4323", "--workers", "1"]
