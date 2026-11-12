import json
from openai import OpenAI
from config import OPENAI_API_KEY, OPENAI_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)

def create_plan(goal: str) -> list[str]:
    """Generates an ordered list of concrete, actionable tasks for a given goal."""
    prompt = (
        f"You are an autonomous engineering planner.\n"
        f"Goal: {goal}\n\n"
        f"Return ONLY a raw JSON array of concise steps. "
        f"Example: [\"Analyze goal\", \"Write scaffold\", \"Run tests\"]"
    )
    
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        content = response.choices[0].message.content.strip()
        # Clean potential markdown wrapping
        if content.startswith("```json"):
            content = content[7:-3].strip()
        elif content.startswith("```"):
            content = content[3:-3].strip()
        return json.loads(content)
    except Exception as e:
        print(f"[Error generating plan via LLM: {e}]. Falling back to baseline.")
        return [
            f"Analyze requirements for: {goal}",
            "Initialize repository and file structure",
            "Write core implementation",
            "Generate test cases and run verification",
            "Review outputs and clean up"
        ]
