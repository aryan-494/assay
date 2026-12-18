
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY packages/assay ./packages/assay

RUN pip install --no-cache-dir -e ./packages/assay

COPY apps/api ./apps/api

EXPOSE 8000

CMD ["uvicorn", "main:app", "--app-dir", "apps/api", "--host", "0.0.0.0", "--port", "8000"]
