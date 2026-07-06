FROM python:3.11-slim

WORKDIR /app

# System deps needed by lightgbm
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY final.csv .

EXPOSE 8000

ENV ALLOWED_ORIGINS="http://localhost:5500,http://127.0.0.1:5500,http://localhost:8080,http://localhost"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
