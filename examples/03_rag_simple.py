"""
Contoh 03 — Simple RAG (Retrieval-Augmented Generation)
Menjawab pertanyaan berdasarkan dokumen menggunakan pencarian semantik sederhana.
"""

import os
import math
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")

KNOWLEDGE_BASE = [
    {"id": 1, "judul": "Pengenalan ML", "isi": "Machine Learning memungkinkan komputer belajar dari data tanpa pemrograman eksplisit. Tiga tipe utama: supervised, unsupervised, reinforcement learning."},
    {"id": 2, "judul": "Deep Learning", "isi": "Deep Learning memakai jaringan saraf berlapis untuk memproses data. Setiap lapisan mempelajari representasi yang semakin abstrak."},
    {"id": 3, "judul": "NLP", "isi": "NLP berfokus pada interaksi komputer dengan bahasa manusia: terjemahan mesin, analisis sentimen, chatbot."},
    {"id": 4, "judul": "LLM", "isi": "Large Language Models seperti GPT-4 dilatih pada miliaran token teks dan mampu menghasilkan teks natural dalam berbagai konteks."},
    {"id": 5, "judul": "AI Agent", "isi": "AI Agent merencanakan dan mengeksekusi serangkaian aksi untuk mencapai tujuan, menggunakan tools, memori, dan kemampuan penalaran."},
]


def build_embedding(text: str) -> list:
    resp = openai_client.embeddings.create(model="text-embedding-ada-002", input=text)
    return resp.data[0].embedding


def calc_similarity(vec_a: list, vec_b: list) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a ** 2 for a in vec_a))
    mag_b = math.sqrt(sum(b ** 2 for b in vec_b))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def retrieve(query: str, top_k: int = 2) -> list:
    q_vec = build_embedding(query)
    ranked = sorted(
        KNOWLEDGE_BASE,
        key=lambda doc: calc_similarity(q_vec, build_embedding(doc["isi"])),
        reverse=True,
    )
    return ranked[:top_k]


def answer_with_rag(pertanyaan: str) -> str:
    docs = retrieve(pertanyaan)
    context = "\n\n".join(f"[{d['judul']}] {d['isi']}" for d in docs)

    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "Jawab pertanyaan hanya berdasarkan konteks berikut. Jika tidak ada, katakan tidak tahu.",
            },
            {"role": "user", "content": f"Konteks:\n{context}\n\nPertanyaan: {pertanyaan}"},
        ],
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    questions = [
        "Apa perbedaan Machine Learning dan Deep Learning?",
        "Bagaimana cara kerja AI Agent?",
        "Apa itu NLP?",
    ]
    for q in questions:
        print(f"Q: {q}")
        print(f"A: {answer_with_rag(q)}\n{'─'*55}\n")
