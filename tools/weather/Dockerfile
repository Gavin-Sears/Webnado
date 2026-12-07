FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libeccodes0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY tools/weather/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY tools/weather ./weather
EXPOSE 8080
# Mount persistent storage at /data. Set ORIGIN to the site origin(s), comma-separated, and RAW_CACHE_GB to
# what the volume can spare for downloaded HRRR hours (about 0.5 GB each).
ENV ORIGIN=https://YOUR-ACCOUNT.github.io RAW_CACHE_GB=4
CMD python weather/service.py --host 0.0.0.0 --port ${PORT:-8080} --data /data --origin "$ORIGIN" --raw-cache-gb "$RAW_CACHE_GB" --trust-proxy
