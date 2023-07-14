"""
Contoh 05 — Structured Output
Mendapatkan output JSON terstruktur dari model AI untuk berbagai keperluan.
"""

import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-4")


def parse_product_info(description: str) -> dict:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "Ekstrak informasi produk dari teks dan kembalikan sebagai JSON."},
            {"role": "user", "content": description},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def detect_sentiment(text: str) -> dict:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": 'Analisis sentimen teks. Return JSON: {"label":"positif/negatif/netral","score":0-1,"emotions":[],"summary":""}',
            },
            {"role": "user", "content": text},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def generate_itinerary(destination: str, days: int, budget: str) -> dict:
    resp = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": 'Buat rencana perjalanan. Return JSON: {"destination":"","duration":"","itinerary":[{"day":1,"morning":"","afternoon":"","evening":""}],"tips":[],"transport":""}',
            },
            {"role": "user", "content": f"Tujuan: {destination}, {days} hari, budget: {budget}"},
        ],
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


if __name__ == "__main__":
    print("=== Info Produk ===")
    desc = "MacBook Pro M3 14 inci dilengkapi RAM 18GB dan SSD 512GB, harga sekitar Rp 28 juta, cocok untuk developer dan desainer."
    info = parse_product_info(desc)
    print(json.dumps(info, indent=2, ensure_ascii=False))

    print("\n=== Deteksi Sentimen ===")
    review = "Barangnya cepat sampai dan sesuai deskripsi, tapi packagingnya kurang rapi. Overall puas kok!"
    sentiment = detect_sentiment(review)
    print(json.dumps(sentiment, indent=2, ensure_ascii=False))

    print("\n=== Itinerary Perjalanan ===")
    trip = generate_itinerary("Yogyakarta", 3, "3 juta rupiah")
    print(json.dumps(trip, indent=2, ensure_ascii=False))
