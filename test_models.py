import requests
import time

URL = "http://127.0.0.1:8081"
MODELS = ["gemma3_base", "gemma3_finetuned", "medgemma"]

for m in MODELS:
    print(f"\n--- Loading {m} ---")
    r1 = requests.post(f"{URL}/api/load", json={"model": m})
    print(f"Load trigger: {r1.status_code}")
    
    loaded = False
    for i in range(40):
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
        continue
        
    print(f"[OK] {m} is loaded. Testing inference...")
    r3 = requests.post(f"{URL}/api/classify", json={"model": m, "symptoms": "목이 아프고 열이 납니다.", "opt_level": 0})
    if r3.status_code == 200:
        parsed = r3.json().get('parsed', {})
        disease = parsed.get("대표 질환", "N/A")
        print(f"[SUCCESS] {m} inferred disease: {disease}")
    else:
        print(f"[FAIL] {m} inference returned error: {r3.text}")
