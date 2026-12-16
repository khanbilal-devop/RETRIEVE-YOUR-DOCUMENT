# The results page in a container: docker compose up, then open http://localhost:8000
FROM python:3.12-slim

WORKDIR /app
# Show messages at once in docker logs.
ENV PYTHONUNBUFFERED=1

# Only what the page needs (not torch, docling or the embedding models).
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# The code and the committed results (.dockerignore keeps out everything else).
COPY . .

EXPOSE 8000
ENTRYPOINT ["python", "-m", "src.app", "--host", "0.0.0.0", "--port", "8000"]
