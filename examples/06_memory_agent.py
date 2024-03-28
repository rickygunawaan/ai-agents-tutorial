"""
Contoh 06 — Agent dengan Memori
Agent yang mengingat fakta penting dari percakapan sebelumnya.
"""

import os
import re
import json
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


class PersistentAgent:
    def __init__(self, agent_name: str = "Aria"):
        self.agent_name = agent_name
        self.recent_turns: list = []
        self.fact_store: list = []
        self.max_turns = 20

    def _fact_context(self) -> str:
        if not self.fact_store:
            return ""
        lines = [f"- {f['fact']}" for f in self.fact_store[-10:]]
        return "Yang sudah kamu ketahui tentang pengguna:\n" + "\n".join(lines)

    def _compress(self):
        if len(self.recent_turns) <= self.max_turns:
            return
        old_turns = self.recent_turns[:-10]
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Ekstrak fakta penting tentang pengguna dari percakapan ini. Satu fakta per baris."},
                {"role": "user", "content": json.dumps(old_turns)},
            ],
        )
        for line in resp.choices[0].message.content.strip().split("\n"):
            if line.strip():
                self.fact_store.append({"fact": line.strip(), "ts": datetime.now().isoformat()})
        self.recent_turns = self.recent_turns[-10:]

    def chat(self, user_input: str) -> str:
        fact_ctx = self._fact_context()
        sys_instruction = f"Kamu adalah {self.agent_name}, asisten AI yang mengingat percakapan.\n{fact_ctx}\n\nJika pengguna memberi info penting, tandai [INGAT: fakta]."

        msg_history = [{"role": "system", "content": sys_instruction}] + self.recent_turns
        msg_history.append({"role": "user", "content": user_input})

        resp = openai_client.chat.completions.create(model=LLM_MODEL, messages=msg_history)
        reply = resp.choices[0].message.content

        for fact in re.findall(r"\[INGAT: (.+?)\]", reply):
            self.fact_store.append({"fact": fact, "ts": datetime.now().isoformat()})
        reply = re.sub(r"\s*\[INGAT: .+?\]", "", reply).strip()

        self.recent_turns += [{"role": "user", "content": user_input}, {"role": "assistant", "content": reply}]
        self._compress()
        return reply

    def show_facts(self):
        print(f"\n── Fakta tersimpan ({len(self.fact_store)}) ──")
        for f in self.fact_store:
            print(f"  • {f['fact']}")


if __name__ == "__main__":
    agent = PersistentAgent("Aria")

    turns = [
        "Halo! Nama aku Rian, aku kerja sebagai data scientist.",
        "Aku lagi belajar LLM dan prompt engineering.",
        "Tools favoritku Python sama LangChain.",
        "Coba ingat — siapa aku dan apa pekerjaanku?",
        "Tools apa yang aku suka?",
    ]

    for turn in turns:
        print(f"\nUser : {turn}")
        reply = agent.chat(turn)
        print(f"Aria : {reply}")

    agent.show_facts()
