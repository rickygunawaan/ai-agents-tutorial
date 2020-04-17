"""
Contoh 01 — Basic Chat dengan OpenAI
Penggunaan dasar OpenAI Chat Completion API beserta riwayat percakapan.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def query(user_input: str, sys_instruction: str = "You are a helpful assistant.") -> str:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": sys_instruction},
            {"role": "user", "content": user_input},
        ],
        temperature=0.7,
    )
    return resp.choices[0].message.content


def query_with_context(msg_history: list) -> str:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=msg_history,
        temperature=0.7,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    # Contoh 1 — pertanyaan tunggal
    print("=== Chat Sederhana ===")
    jawaban = query("Apa itu kecerdasan buatan?")
    print(f"AI: {jawaban}\n")

    # Contoh 2 — percakapan multi-turn
    print("=== Percakapan Multi-Turn ===")
    msg_history = [
        {"role": "system", "content": "Kamu adalah asisten ramah berbahasa Indonesia."},
        {"role": "user", "content": "Siapa namamu?"},
    ]
    jawaban = query_with_context(msg_history)
    print(f"AI: {jawaban}")

    msg_history.append({"role": "assistant", "content": jawaban})
    msg_history.append({"role": "user", "content": "Apa saja yang bisa kamu bantu?"})

    jawaban = query_with_context(msg_history)
    print(f"AI: {jawaban}")
