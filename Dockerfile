# The whole project in one image: every layer that runs without a GPU, and the results site.
# docker-compose.yml starts it twice (the pipeline, and the site) beside Chroma and Qdrant:
#   docker compose up --build
FROM python:3.12-slim

# git: the pipeline clones the benchmark with it. libgl1, libglib2.0-0: what Docling's image tools need.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Show messages at once in docker logs. Downloaded models stay in libraries/ (a folder of the machine,
# see docker-compose.yml), so they are fetched once, not on every start.
ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/libraries/embedding_models \
    XDG_CACHE_HOME=/app/libraries/cache

# Every library at the exact version the results were made with (torch as its CPU build).
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

# The code, the settings and the experiments. The data (input/, output/, libraries/) is not copied:
# docker-compose.yml mounts those folders from the machine.
COPY . .

EXPOSE 8000
# The site by default; the pipeline service starts python -m src.pipeline instead.
ENTRYPOINT ["python", "-m", "src.app", "--host", "0.0.0.0"]
