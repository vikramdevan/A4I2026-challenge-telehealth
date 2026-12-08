FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    GOOGLE_CLOUD_PROJECT=qwiklabs-gcp-00-bf8ffd42eeb5 \
    GOOGLE_CLOUD_LOCATION=us-central1 \
    GOOGLE_GENAI_USE_VERTEXAI=TRUE \
    A4I_DATASET=ms_a4i_telehealth \
    A4I_LOCATION=US

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent ./agent
COPY app ./app
COPY sql ./sql

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
