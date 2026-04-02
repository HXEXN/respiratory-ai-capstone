import requests
import time

URL = "http://127.0.0.1:8081"
m = "gemma3_finetuned"

print(f"--- Loading {m} ---")
r1 = requests.post(f"{URL}/api/load", json={"model": m})
print(f"Load trigger: {r1.status_code}")

loaded = False
for i in range(20):
    try:
        r2 = requests.get(f"{URL}/api/models").json()
        target = next((x for x in r2 if x["key"] == m), None)
        if target and target.get("loaded"):
            loaded = True
            break
    except Exception:
        pass
    time.sleep(2)

if not loaded:
    print(f"[FAIL] {m} failed to load.")
    exit(1)

print(f"[OK] {m} is loaded. Testing inference...")
r3 = requests.post(f"{URL}/api/classify", json={"model": m, "symptoms": "목이 떨어질 정도로 아프고 열이 펄펄 끓습니다. 콧물도 나고요.", "opt_level": 0})
if r3.status_code == 200:
    print(f"\n[RAW OUTPUT]\n{r3.json().get('raw')}\n")
    print(f"\n[PARSED OUTPUT]\n{r3.json().get('parsed')}\n")
else:
    print(f"[FAIL] {m} inference returned error: {r3.text}")
