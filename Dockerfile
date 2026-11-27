FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 1000 app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir -e ".[sqlite]"
RUN mkdir -p /app/state && chown app:app /app/state
USER app
ENV FINAGENT_CHECKPOINT_DB=/app/state/checkpoints.sqlite
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "finagent.api:app", "--host", "0.0.0.0", "--port", "8000"]
