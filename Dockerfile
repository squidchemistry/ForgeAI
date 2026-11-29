# ForgeAI public demo: the web UI in read-only mode with the committed runs.
# Works on Hugging Face Spaces (Docker SDK, port 7860, user 1000) and Render (sets $PORT).
# The model server is NOT in the image: set FORGE_OLLAMA_URL to a running Ollama server
# (for example the Kaggle GPU notebook in cloud/) to enable chat. See HOSTING.md.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FORGE_READ_ONLY=1

WORKDIR /app

# dependencies first, so code edits don't reinstall them
COPY pyproject.toml README.md ./
COPY forgeai ./forgeai
RUN pip install ".[ui]"

COPY forgeai.yaml ./
COPY demos ./demos
COPY runs ./runs

# Hugging Face Spaces runs the container as uid 1000; the LLM disk cache is written under /app
RUN useradd --create-home --uid 1000 forge && chown -R forge /app
USER forge

EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/runs')"
CMD ["sh", "-c", "forge ui --host 0.0.0.0 --port ${PORT:-7860} --read-only"]
