#!/usr/bin/env bash
set -euo pipefail

# 1. Verify DNS resolution
if ! getent hosts registry.ollama.ai >/dev/null 2>&1; then
    echo "[net-auto] DNS resolution failed; restoring /etc/resolv.conf..."
    sudo chattr -i /etc/resolv.conf 2>/dev/null || true
    printf "nameserver 8.8.8.8\nnameserver 1.1.1.1\n" | sudo tee /etc/resolv.conf >/dev/null
    sudo chattr +i /etc/resolv.conf 2>/dev/null || true
fi

# 2. Ensure Ollama daemon is running on port 11434
if ! curl -sf -m 5 http://127.0.0.1:11434/ >/dev/null 2>&1; then
    echo "[net-auto] Starting Ollama daemon..."
    if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
        sudo systemctl start ollama || (nohup ollama serve >>"$HOME/ollama.log" 2>&1 &)
    else
        nohup ollama serve >>"$HOME/ollama.log" 2>&1 &
    fi
    for _ in {1..10}; do
        if curl -sf -m 5 http://127.0.0.1:11434/ >/dev/null 2>&1; then
            echo "[net-auto] Ollama API is online at 127.0.0.1:11434"
            break
        fi
        sleep 1
    done
fi
