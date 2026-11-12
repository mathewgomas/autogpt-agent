import requests

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

def ask(prompt: str, model: str = "qwen2.5-coder:1.5b") -> str:
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        },
        timeout=300
    )

    response.raise_for_status()

    return response.json()["response"]
