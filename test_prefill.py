import requests
import json
import time

URL = "http://127.0.0.1:8081"
m = "gemma3_finetuned"

symptoms = "목이 떨어질 정도로 아프고 열이 펄펄 끓습니다. 콧물도 나고요."
payload = {"model": m, "symptoms": symptoms, "opt_level": 0, "prefill_json": True}

r3 = requests.post(f"{URL}/api/classify", json=payload)
if r3.status_code == 200:
    print(f"\n[RAW OUTPUT]\n{r3.json().get('raw')}\n")
    print(f"\n[PARSED OUTPUT]\n{r3.json().get('parsed')}\n")
else:
    print(f"[FAIL] {m} inference returned error: {r3.text}")
