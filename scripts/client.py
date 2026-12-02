# this code is for openai compatible api for 

import sys 
import time 
import openai 

client = openai.OpenAI(base_url="http://localhost:30000/v1", api_key="")
MODEL = "Qwen/Qwen3-0.6B"
NO_THINK = {"chat_template_kwargs":{"enable_thinking":False}}

def chat(prompt: str) -> str: 
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512, 
        extra_body=NO_THINK
    )
    return response.choices[0].message.content


def chat_stream(prompt: str) -> None:
    """streaming request: print tokens as they arrive, measure TTFT."""
    start = time.time()
    first = None

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        stream=True,
        extra_body=NO_THINK,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            if first is None:
                first = time.time() - start
            print(delta, end="", flush=True)
    print(f"\n\n[TTFT: {first:.3f}s | total: {time.time() - start:.3f}s]")


if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "Introduce yourself in one sentence."
    print("--- normal ---")
    print(chat(prompt))
    print("\n--- streaming ---")
    chat_stream(prompt)