#!/usr/bin/env bash
set -euo pipefail

# 1. Verify DNS resolution
if ! getent hosts registry.ollama.ai >/dev/null 2>&1; then
    echo "[net-auto] DNS resolution failed; restoring /etc/resolv.conf..."
    sudo chattr -i /etc/resolv.conf 2>/dev/null || true
    printf "nameserver 8.8.8.8\nnameserver 1.1.1.1\n" | sudo tee /etc/resolv.conf >/dev/null
    sudo chattr +i /etc/resolv.conf 2>/dev/null || true
fi

# 2. Rotate oversized Ollama log without truncating active evidence
LOG_FILE="$HOME/ollama.log"
if [ -f "$LOG_FILE" ] && [ "$(wc -c < "$LOG_FILE")" -gt 5242880 ]; then
    mv "$LOG_FILE" "$HOME/ollama-$(date +%Y%m%d-%H%M%S).log"
fi

# 3. Ensure Ollama daemon is running on port 11434 and fail loudly if unreachable
if ! curl -sf -m 5 http://127.0.0.1:11434/ >/dev/null 2>&1; then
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
