# SRE Triad Agent — Hugging Face Spaces (Docker SDK, non-root UID 1000, port 7860).
# Defaults to Cloud Sandbox Mode (SRE_DEMO_MODE=1); set SRE_DEMO_MODE=0 and live endpoints/keys for Live Cluster Mode.
FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.12.10

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    SRE_DEMO_MODE=1 \
    SRE_DATA_DIR=/app/data \
    SRE_DEMO_DIR=/app/data/otel-demo \
    SRE_CRITIC_A2A_URL=http://127.0.0.1:8001 \
    SRE_VERIFY_WAIT_SECONDS=1.5 \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project --no-dev

COPY src ./src
COPY seeds ./seeds
COPY start_space.sh ./start_space.sh
RUN uv sync --locked --no-dev \
    && sed -i 's/\r$//' /app/start_space.sh \
    && chmod +x /app/start_space.sh \
    && useradd -m -u 1000 user \
    && mkdir -p /app/data /app/data/otel-demo /home/user/.streamlit /home/user/.cache/huggingface \
    && chown -R 1000:1000 /app/data /home/user /app/start_space.sh

USER user
EXPOSE 7860
CMD ["/app/start_space.sh"]
