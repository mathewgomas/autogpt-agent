from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:11434/v1",
    api_key="ollama"
)

response = client.chat.completions.create(
    model="qwen2.5:0.5b",
    messages=[
        {
            "role": "user",
            "content": "Reply with exactly: Ollama API works"
        }
    ]
)

print(response.choices[0].message.content)
