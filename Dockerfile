# Stage 1: train the model inside the build so the image is self-contained
FROM python:3.11-slim AS train
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churn churn
RUN python -m churn.train

# Stage 2: slim serving image with only the trained artifacts
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY churn churn
COPY --from=train /app/models models
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "churn.serve:app", "--host", "0.0.0.0", "--port", "8000"]
