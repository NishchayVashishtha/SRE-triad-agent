#!/usr/bin/env bash
set -euo pipefail

export SRE_DEMO_MODE="${SRE_DEMO_MODE:-1}"
export SRE_MODEL="${SRE_MODEL:-gemini/gemini-3.5-flash-lite}"
export SRE_DATA_DIR="${SRE_DATA_DIR:-/app/data}"
export SRE_DEMO_DIR="${SRE_DEMO_DIR:-/app/data/otel-demo}"
export SRE_CRITIC_A2A_URL="${SRE_CRITIC_A2A_URL:-http://127.0.0.1:8001}"
export SRE_VERIFY_WAIT_SECONDS="${SRE_VERIFY_WAIT_SECONDS:-1.5}"
export SRE_FALLBACK_MODELS="${SRE_FALLBACK_MODELS:-gemini/gemini-flash-latest,gemini/gemini-3.5-flash-lite,gemini/gemini-3.1-flash-lite,openrouter/nvidia/nemotron-3-super-120b-a12b:free,groq/openai/gpt-oss-120b}"

mkdir -p "$SRE_DATA_DIR" "$SRE_DEMO_DIR"

echo "Starting A2A Critic service on 127.0.0.1:8001..."
sre-triage a2a-critic --host 127.0.0.1 --port 8001 &
CRITIC_PID=$!

cleanup() {
    if kill -0 "$CRITIC_PID" 2>/dev/null; then
        kill "$CRITIC_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

python - <<'PY'
import sys, time, urllib.request
url = "http://127.0.0.1:8001/.well-known/agent-card.json"
for _ in range(60):
    try:
        with urllib.request.urlopen(url, timeout=1) as resp:
            if resp.status == 200:
                print(f"A2A Critic ready at {url}")
                sys.exit(0)
    except Exception:
        time.sleep(0.5)
print("WARNING: A2A Critic did not become ready within 30s; continuing with local critic fallback", file=sys.stderr)
PY

if [ "$SRE_DEMO_MODE" = "1" ] || [ "$SRE_DEMO_MODE" = "true" ] || [ "$SRE_DEMO_MODE" = "yes" ] || [ "$SRE_DEMO_MODE" = "on" ]; then
    echo "Running idempotent demo seed..."
    python -m sre_triage.demo_seed || echo "WARNING: demo_seed failed; continuing to UI" >&2
fi

echo "Starting Streamlit UI on 0.0.0.0:${PORT:-7860}..."
exec streamlit run src/sre_triage/ui.py \
    --server.port="${PORT:-7860}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
