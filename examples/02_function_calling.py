"""
Contoh 02 — Function Calling
Mengintegrasikan fungsi Python sebagai tools yang dapat dipanggil model.
"""

import os
import json
import math
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

# Definisi tool schema
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "kalkulator",
            "description": "Hitung operasi matematika: tambah, kurang, kali, bagi, pangkat, akar",
            "parameters": {
                "type": "object",
                "properties": {
                    "operasi": {
                        "type": "string",
                        "enum": ["tambah", "kurang", "kali", "bagi", "pangkat", "akar"],
                    },
                    "x": {"type": "number", "description": "Angka pertama"},
                    "y": {"type": "number", "description": "Angka kedua (tidak perlu untuk akar)"},
                },
                "required": ["operasi", "x"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "info_cuaca",
            "description": "Ambil informasi cuaca kota (simulasi)",
            "parameters": {
                "type": "object",
                "properties": {
                    "nama_kota": {"type": "string"},
                },
                "required": ["nama_kota"],
            },
        },
    },
]


def kalkulator(operasi: str, x: float, y: float = None) -> dict:
    ops = {
        "tambah": lambda: x + y,
        "kurang": lambda: x - y,
        "kali": lambda: x * y,
        "bagi": lambda: x / y if y != 0 else "Error: bagi nol",
        "pangkat": lambda: math.pow(x, y),
        "akar": lambda: math.sqrt(x),
    }
    return {"nilai": ops[operasi]()}


def info_cuaca(nama_kota: str) -> dict:
    db = {
        "jakarta": {"suhu": 32, "kondisi": "Cerah berawan", "kelembaban": 75},
        "bandung": {"suhu": 22, "kondisi": "Sejuk", "kelembaban": 80},
        "surabaya": {"suhu": 34, "kondisi": "Panas", "kelembaban": 70},
    }
    return db.get(nama_kota.lower(), {"suhu": 28, "kondisi": "Data tidak tersedia", "kelembaban": 65})


def execute_tool(tool_name: str, args: dict) -> str:
    if tool_name == "kalkulator":
        return json.dumps(kalkulator(**args))
    if tool_name == "info_cuaca":
        return json.dumps(info_cuaca(**args))
    return json.dumps({"error": f"Tool tidak dikenal: {tool_name}"})


def run_with_tools(user_input: str) -> str:
    msg_history = [{"role": "user", "content": user_input}]

    while True:
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=msg_history,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        if resp.choices[0].finish_reason == "tool_calls":
            msg_history.append(msg)
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                output = execute_tool(tc.function.name, args)
                msg_history.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                })
        else:
            return msg.content


if __name__ == "__main__":
    queries = [
        "Berapa hasil 256 pangkat 0.5?",
        "Bagaimana cuaca Bandung saat ini?",
        "Hitung 88 kali 37 dan ceritakan cuaca Jakarta.",
    ]
    for q in queries:
        print(f"User : {q}")
        print(f"AI   : {run_with_tools(q)}\n")
