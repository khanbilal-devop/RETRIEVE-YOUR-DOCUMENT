# The results site in a container: docker compose up, then open http://localhost:8000
# (or the port in APP_PORT: docker-compose.yml uses the same port here and on the machine).
FROM python:3.12-slim

WORKDIR /app
# Show messages at once in docker logs.
ENV PYTHONUNBUFFERED=1

# Only what the site needs (not torch, docling or the embedding models).
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# The code and the committed results (.dockerignore keeps out everything else).
COPY . .

EXPOSE 8000
ENTRYPOINT ["python", "-m", "src.app", "--host", "0.0.0.0"]
