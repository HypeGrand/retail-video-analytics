# Reproducible CPU environment for the retail analytics pipeline.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg curl libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY src/ src/
COPY configs/ configs/
COPY scripts/ scripts/
COPY run_pipeline.py .
# Staff enrolment (embedding vectors only, no images): part of the configuration.
COPY models/staff_gallery/ models/staff_gallery/
# Pretrained weights are downloaded at build time (not shipped in the ZIP).
RUN sh scripts/download_models.sh

# Mount the two videos into /app/raw_videos and the results folder into /app/outputs:
#   docker run --rm -v $PWD/raw_videos:/app/raw_videos -v $PWD/outputs:/app/outputs retail-analytics
CMD ["python", "run_pipeline.py"]
