#!/usr/bin/env bash
set -euo pipefail

# 1. Verify DNS resolution
if ! getent hosts registry.ollama.ai >/dev/null 2>&1; then
    echo "[net-auto] DNS resolution failed; restoring /etc/resolv.conf..."
    sudo chattr -i /etc/resolv.conf 2>/dev/null || true
    printf "nameserver 8.8.8.8\nnameserver 1.1.1.1\n" | sudo tee /etc/resolv.conf >/dev/null
    sudo chattr +i /etc/resolv.conf 2>/dev/null || true
fi

LOG_FILE="$HOME/ollama.log"
export LLAMA_ARG_CACHE_RAM="${LLAMA_ARG_CACHE_RAM:-512}"

# 2. Ensure Ollama daemon is running on port 11434 and fail loudly if unreachable
if ! curl -sf -m 5 http://127.0.0.1:11434/ >/dev/null 2>&1; then
    if [ -f "$LOG_FILE" ] && [ "$(wc -c < "$LOG_FILE")" -gt 5242880 ]; then
        mv "$LOG_FILE" "$HOME/ollama-$(date +%Y%m%d-%H%M%S).log"
    fi
    echo "[net-auto] Starting Ollama daemon..."
    if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
        sudo systemctl start ollama || (nohup ollama serve >>"$LOG_FILE" 2>&1 &)
    else
        nohup ollama serve >>"$LOG_FILE" 2>&1 &
    fi
    ready=0
    for _ in {1..15}; do
        if curl -sf -m 5 http://127.0.0.1:11434/ >/dev/null 2>&1; then
            echo "[net-auto] Ollama API is online at 127.0.0.1:11434"
            ready=1
            break
        fi
        sleep 1
    done
    if [ "$ready" -ne 1 ]; then
        echo "[net-auto] ERROR: Ollama API failed to become ready on 127.0.0.1:11434" >&2
        exit 1
    fi
fi

# 3. Verify real 1-token inference and pre-load model (catches wedged runners)
PROBE_MODEL="${OLLAMA_MODEL:-qwen2.5-coder:1.5b}"
PROBE_PAYLOAD=$(printf '{"model":"%s","prompt":"ok","stream":false,"keep_alive":"15m","options":{"num_predict":1}}' "$PROBE_MODEL")
if ! curl -sf -m 90 http://127.0.0.1:11434/api/generate -d "$PROBE_PAYLOAD" >/dev/null 2>&1; then
    echo "[net-auto] Inference probe failed for $PROBE_MODEL; restarting Ollama..."
    if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
        sudo systemctl restart ollama || true
    else
        pkill -f "ollama serve" || true
        sleep 1
        nohup ollama serve >>"${LOG_FILE:-$HOME/ollama.log}" 2>&1 &
    fi
    sleep 3
    curl -sf -m 90 http://127.0.0.1:11434/api/generate -d "$PROBE_PAYLOAD" >/dev/null
fi

# 4. Verify Postgres reachability when DATABASE_URL is configured
if [ -n "${DATABASE_URL:-}" ] && command -v pg_isready >/dev/null 2>&1; then
    pg_isready -q -d "$DATABASE_URL" || { echo "[net-auto] ERROR: Postgres unreachable at DATABASE_URL" >&2; exit 1; }
fi
