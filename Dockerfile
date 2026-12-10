FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY pdfbookparser ./pdfbookparser

RUN python -m pip install ".[pdf]"

EXPOSE 8765

CMD ["python", "-m", "pdfbookparser.server", "--host", "0.0.0.0", "--port", "8765"]
