import os
from openai import OpenAI
from config import CODER_MODEL, LLM_API_KEY, LLM_BASE_URL, LLM_TIMEOUT


def warm(model: str | None = None) -> str:
    target_model = model or os.getenv("WARM_MODEL", CODER_MODEL)
    client = OpenAI(
        base_url=LLM_BASE_URL,
        api_key=LLM_API_KEY,
        timeout=LLM_TIMEOUT,
        max_retries=0,
    )
    response = client.chat.completions.create(
        model=target_model,
        messages=[{"role": "user", "content": "Ready?"}],
        max_tokens=16,
    )
    return (response.choices[0].message.content or "").strip()


if __name__ == "__main__":
    chosen = os.getenv("WARM_MODEL", CODER_MODEL)
    print(f"Warming {chosen} (timeout={LLM_TIMEOUT}s)...")
    print(warm(chosen))
