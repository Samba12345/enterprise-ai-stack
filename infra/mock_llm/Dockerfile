FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi==0.115.6 uvicorn==0.34.0

COPY infra/mock_llm /app/infra/mock_llm

EXPOSE 8000

CMD ["uvicorn", "infra.mock_llm.server:app", "--host", "0.0.0.0", "--port", "8000"]
