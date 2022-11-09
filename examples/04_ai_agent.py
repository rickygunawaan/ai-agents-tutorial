"""
Contoh 04 — AI Agent dengan Tools
Agent yang menggunakan tools secara iteratif untuk menyelesaikan tugas.
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

AVAILABLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_lookup",
            "description": "Cari informasi di internet (simulasi)",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute",
            "description": "Hitung ekspresi matematika sederhana",
            "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "store_note",
            "description": "Simpan catatan ke memori agent",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["label", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_note",
            "description": "Ambil catatan dari memori agent",
            "parameters": {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]},
        },
    },
]


class ToolAgent:
    def __init__(self, name: str = "Agent"):
        self.name = name
        self.notes: dict = {}
        self.sys_instruction = f"""Kamu adalah {name}, AI agent yang menggunakan tools untuk menyelesaikan tugas.
Tools tersedia: web_lookup, compute, store_note, load_note.
Gunakan tools secara efisien dan rencanakan langkah sebelum bertindak."""

    def _run_tool(self, tool_name: str, args: dict) -> str:
        if tool_name == "web_lookup":
            q = args["query"]
            return json.dumps({"results": [f"Informasi tentang '{q}': temuan relevan dari sumber terpercaya."]})

        if tool_name == "compute":
            expr = args["expr"]
            safe_chars = set("0123456789+-*/()%. ")
            if all(c in safe_chars for c in expr):
                try:
                    val = eval(expr)  # noqa: S307
                    return json.dumps({"expr": expr, "result": val})
                except Exception as exc:
                    return json.dumps({"error": str(exc)})
            return json.dumps({"error": "Ekspresi tidak aman"})

        if tool_name == "store_note":
            self.notes[args["label"]] = args["content"]
            return json.dumps({"status": "tersimpan", "label": args["label"]})

        if tool_name == "load_note":
            val = self.notes.get(args["label"])
            return json.dumps({"label": args["label"], "content": val} if val else {"error": "tidak ditemukan"})

        return json.dumps({"error": f"Tool tidak dikenal: {tool_name}"})

    def run(self, task: str, max_steps: int = 10) -> str:
        print(f"\n[{self.name}] Tugas: {task}")
        print("─" * 50)

        msg_history = [
            {"role": "system", "content": self.sys_instruction},
            {"role": "user", "content": task},
        ]

        for step in range(max_steps):
            resp = openai_client.chat.completions.create(
                model=LLM_MODEL,
                messages=msg_history,
                tools=AVAILABLE_TOOLS,
                tool_choice="auto",
            )
            msg = resp.choices[0].message

            if resp.choices[0].finish_reason == "stop":
                print(f"\n[{self.name}] Selesai ({step + 1} langkah).")
                return msg.content

            if resp.choices[0].finish_reason == "tool_calls":
                msg_history.append(msg)
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments)
                    print(f"  [{step+1}] {tc.function.name}({args})")
                    output = self._run_tool(tc.function.name, args)
                    msg_history.append({"role": "tool", "tool_call_id": tc.id, "content": output})

        return "Batas langkah maksimum tercapai."


if __name__ == "__main__":
    agent = ToolAgent(name="Nexus")

    tasks = [
        "Cari info Python programming, hitung 15 * 24, simpan hasilnya sebagai catatan 'perkalian'.",
        "Ambil catatan 'perkalian' dan jelaskan maknanya.",
    ]
    for task in tasks:
        result = agent.run(task)
        print(f"\nHasil: {result}\n{'='*55}")
