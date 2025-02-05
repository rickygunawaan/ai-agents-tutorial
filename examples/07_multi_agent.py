"""
Contoh 07 — Multi-Agent System
Beberapa agent spesialis bekerja sama di bawah koordinasi satu orchestrator.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


class SpecialistAgent:
    def __init__(self, name: str, role: str, expertise: str):
        self.name = name
        self.role = role
        self.expertise = expertise

    def handle(self, task: str, prior_context: str = "") -> str:
        sys_msg = f"Kamu adalah {self.name}, seorang {self.role} dengan keahlian: {self.expertise}. Jawab singkat dan fokus."
        if prior_context:
            sys_msg += f"\n\nKonteks sebelumnya:\n{prior_context}"
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": task},
            ],
            temperature=0.7,
        )
        return resp.choices[0].message.content

    def __repr__(self):
        return f"[{self.name}]"


class CoordinatorAgent:
    def __init__(self, specialists: list):
        self.specialists = {s.name: s for s in specialists}
        self.work_log: dict = {}

    def _pick_specialist(self, task: str) -> str:
        roster = "\n".join(f"- {n}: {s.role} ({s.expertise})" for n, s in self.specialists.items())
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": f"Pilih specialist yang paling tepat untuk tugas ini. Jawab hanya nama specialist:\n{roster}"},
                {"role": "user", "content": task},
            ],
        )
        picked = resp.choices[0].message.content.strip()
        return picked if picked in self.specialists else list(self.specialists.keys())[0]

    def _decompose(self, main_task: str) -> list:
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Pecah tugas menjadi 3-4 sub-tugas spesifik. Format: nomor. sub-tugas"},
                {"role": "user", "content": main_task},
            ],
        )
        return [l.strip() for l in resp.choices[0].message.content.split("\n") if l.strip() and l[0].isdigit()]

    def execute(self, main_task: str) -> str:
        print(f"\n{'='*60}\nTUGAS: {main_task}\n{'='*60}")

        subtasks = self._decompose(main_task)
        print("\nSub-tugas:")
        for st in subtasks:
            print(f"  {st}")

        print("\n── Eksekusi ──")
        for subtask in subtasks:
            specialist_name = self._pick_specialist(subtask)
            specialist = self.specialists[specialist_name]
            ctx = "\n".join(f"{k}: {v[:150]}..." for k, v in self.work_log.items())
            print(f"\n{specialist} ← {subtask[:60]}...")
            output = specialist.handle(subtask, ctx)
            self.work_log[f"{specialist_name}::{subtask[:30]}"] = output
            print(f"  ↳ {output[:120]}...")

        print("\n── Sintesis ──")
        combined = "\n\n".join(f"### {k}\n{v}" for k, v in self.work_log.items())
        resp = openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Rangkum semua hasil tim menjadi laporan akhir yang runtut."},
                {"role": "user", "content": f"Tugas: {main_task}\n\nHasil tim:\n{combined}"},
            ],
        )
        return resp.choices[0].message.content


if __name__ == "__main__":
    team = [
        SpecialistAgent("Researcher", "Analis Riset", "mencari informasi, analisis tren, kompetitor"),
        SpecialistAgent("Strategist", "Ahli Strategi Bisnis", "strategi go-to-market, rencana aksi"),
        SpecialistAgent("Copywriter", "Penulis Konten", "menulis laporan, narasi, dan presentasi menarik"),
        SpecialistAgent("DataAnalyst", "Analis Data", "metrik, KPI, analisis kuantitatif"),
    ]

    coordinator = CoordinatorAgent(team)
    final = coordinator.execute("Susun strategi peluncuran produk SaaS AI untuk segmen UKM di Indonesia")

    print(f"\n{'='*60}\nLAPORAN AKHIR\n{'='*60}\n{final}")
