"""
호흡기 질환 AI 분류 시스템 - 웹 서버 (Flask)
- Gemma 3 4B / MedGemma 4B MLX 모델 지원
- REST API + 토큰 최적화
- 실시간 스트리밍 지원
"""

import json
import os
import sys
import threading
import time
from flask import Flask, request, jsonify, Response, stream_with_context

sys.path.insert(0, os.path.dirname(__file__))

app = Flask(__name__, static_folder="web/static", template_folder="web/templates")

# ── 전역 모델 상태 ──────────────────────────────────────────────
model_registry = {}   # { "gemma3": (model, tokenizer), "medgemma": ... }
model_failures = set()
model_lock = threading.Lock()

try:
    from local_ragas import ragas_evaluator
except ImportError:
    ragas_evaluator = None

MODEL_CONFIGS = {
    "gemma3_base": {
        "path": "models/gemma-3-4b-it-4bit",
        "fused": "",
        "adapter": "",
        "label": "Gemma 3 4B (Vanilla)",
        "color": "#4285F4",
    },
    "gemma3_finetuned": {
        "path": "models/gemma-3-4b-it-4bit",
        "fused": "models/gemma3-fused",
        "adapter": "adapters",
        "label": "Gemma 3 4B (Medical QLoRA)",
        "color": "#FBBC04",
    },
    "medgemma": {
        "path": "models/medgemma-4b-it-4bit",
        "fused": "",
        "adapter": "",
        "label": "MedGemma 4B (Baseline)",
        "color": "#34A853",
    },
}


def get_model_path(key: str):
    """퓨즈 모델이 있으면 퓨즈 경로, 없으면 베이스 경로 반환"""
    cfg = MODEL_CONFIGS[key]
    if cfg.get("fused") and os.path.exists(cfg["fused"]):
        return cfg["fused"], None
    
    adapter = cfg["adapter"] if cfg.get("adapter") and os.path.exists(cfg["adapter"]) else None
    return cfg["path"], adapter


def load_model_bg(key: str):
    """백그라운드 모델 로드 및 선택적 BPE 토큰 주입"""
    from mlx_lm import load as mlx_load

    model_path, adapter_path = get_model_path(key)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"모델 경로 없음: {model_path}")

    model, tokenizer = mlx_load(model_path, adapter_path=adapter_path)
    
    # [PPT 연동] 파인튜닝 모델에만 의료 도메인 토큰 주입 (순수 베이스라인과 차별화)
    if "finetuned" in key:
        bpe_tokens = [
            "뇌수막염", "오심", "추간판탈출증", "욱신거리고", "메스꺼워",
            "따끔거리더니", "콧물이", "가래가", "기관지염", "알레르기", "축농증"
        ]
        if hasattr(tokenizer, "add_tokens"):
            print(f"   [INFO] Adding {len(bpe_tokens)} medical tokens to {key}")
            tokenizer.add_tokens(bpe_tokens)

    return model, tokenizer


# ── 추론 ──────────────────────────────────────────────────────
def run_inference(key: str, symptoms: str, opt_level: int = 0):
    """모델 추론 실행"""
    from mlx_lm import generate
    from token_optimizer import build_prompt

    model, tokenizer = model_registry[key]

    user_content = build_prompt(symptoms, opt_level)
    messages = [{"role": "user", "content": user_content}]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )

    # 파인튜닝 모델이 대화체로 발산하는 문제(Mode Collapse) 방지를 위해
    # Assistant의 답변 시작점(JSON 괄호와 첫 Key)을 강제 주입 (Prefilling)
    prefill_text = ""
    if "finetuned" in key:
        prefill_text = '```json\n{\n  "대표 질환": "'
        prompt += prefill_text

    input_tokens = len(tokenizer.encode(prompt))
    t0 = time.time()

    response = generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=600,
        verbose=False,
    )

    # 강제 주입한 앞부분과 모델이 생성한 뒷부분 결합
    full_response = prefill_text + response if prefill_text else response

    elapsed = round(time.time() - t0, 2)
    output_tokens = len(tokenizer.encode(response))

    return {
        "raw": full_response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed": elapsed,
        "opt_level": opt_level,
        "model": key,
    }


def parse_result(raw: str) -> dict:
    """JSON 응답 파싱 및 AI 멘트 분리 (Regex Fallback 강화)"""
    import json
    import re
    
    # 기본 필드 초기화
    result_dict = {
        "대표 질환": "분석 실패",
        "상위 후보": [],
        "근거 증상": [],
        "_chat_text": ""
    }
    
    try:
        text = raw.strip()
        
        # 0. 사후 처리: 모델이 답변에서 ```json 태그를 남겼을 경우 제거
        text = text.replace("```json", "").replace("```", "").strip()
        
        # 1. 정식 JSON 파싱 시도
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
            json_text = text[start_idx:end_idx+1]
            try:
                parsed = json.loads(json_text)
                result_dict.update(parsed)
                # JSON 구문 앞뒤에 텍스트가 있다면 챗 텍스트로 보존
                chat_before = text[:start_idx].strip()
                chat_after = text[end_idx+1:].strip()
                result_dict["_chat_text"] = chat_before + " " + chat_after
                return result_dict
            except:
                pass # JSON 파싱 실패 시 하단 Regex 로직으로 진행
        
        # 2. Regex Fallback (JSON이 깨졌거나 닫히지 않았을 때)
        # "대표 질환": "..." 추출
        disease_match = re.search(r'["\']대표 질환["\']\s*:\s*["\']([^"\']+)["\']', text)
        if disease_match:
            result_dict["대표 질환"] = disease_match.group(1)
        
        # "상위 후보": [...] 추출
        cand_match = re.search(r'["\']상위 후보["\']\s*:\s*\[([^\]]+)\]', text)
        if cand_match:
            cand_items = re.findall(r'["\']([^"\']+)["\']', cand_match.group(1))
            result_dict["상위 후보"] = cand_items
            
        # "근거 증상": [...] 추출
        basis_match = re.search(r'["\']근거 증상["\']\s*:\s*\[([^\]]+)\]', text)
        if basis_match:
            basis_items = re.findall(r'["\']([^"\']+)["\']', basis_match.group(1))
            result_dict["근거 증상"] = basis_items
            
        # 마지막 정화: 반복 루프가 발생했을 경우 질환명 뒤의 지저분한 것들 제거
        if result_dict["대표 질환"] == "분석 실패" and len(text) > 0:
            # 아예 JSON 형식이 아니라면 첫 줄이나 단어라도 시도
            result_dict["대표 질환"] = text.split('\n')[0].replace('{', '').replace('"', '').strip()[:20]
            
        result_dict["raw_response"] = raw
        return result_dict
        
    except Exception as e:
        return {"raw_response": raw, "_chat_text": str(e), "대표 질환": "오류 발생"}


# ── API 라우트 ────────────────────────────────────────────────

@app.route("/")
def index():
    """메인 페이지 (static file)"""
    return app.send_static_file("index.html")


@app.route("/api/models", methods=["GET"])
def api_models():
    """사용 가능한 모델 목록 + 로드 상태"""
    result = []
    for key, cfg in MODEL_CONFIGS.items():
        path, _ = get_model_path(key)
        available = os.path.exists(path)
        
        # 파인튜닝 모델은 어댑터 또는 퓨즈 모델이 명확히 존재해야 가용성 인정
        if key == "gemma3_finetuned":
            available = os.path.exists(cfg["fused"]) or os.path.exists(cfg["adapter"])

        loaded = key in model_registry
        failed = key in model_failures
        result.append({
            "key": key,
            "label": cfg["label"],
            "color": cfg["color"],
            "available": available,
            "loaded": loaded,
            "failed": failed,
            "path": path,
        })
    return jsonify(result)


@app.route("/api/load", methods=["POST"])
def api_load():
    """모델 로드 요청"""
    data = request.get_json(force=True)
    key = data.get("model", "gemma3")

    if key not in MODEL_CONFIGS:
        return jsonify({"error": f"알 수 없는 모델: {key}"}), 400

    if key in model_registry:
        return jsonify({"status": "already_loaded", "model": key})

    # 로드 전 상태 초기화
    with model_lock:
        if key in model_failures:
            model_failures.remove(key)

    # 백그라운드 로드
    def do_load():
        try:
            m, t = load_model_bg(key)
            with model_lock:
                # 단일 활성 모델 보장 및 완벽한 OOM 누수 방지
                model_registry.clear()
                
                # 가비지 컬렉터 강제 호출
                import gc
                gc.collect()

                model_registry[key] = (m, t)
        except Exception as e:
            print(f"[ERROR] 모델 로드 실패 ({key}): {e}")
            with model_lock:
                model_failures.add(key)

    thread = threading.Thread(target=do_load, daemon=True)
    thread.start()
    return jsonify({"status": "loading", "model": key})


@app.route("/api/load/status", methods=["GET"])
def api_load_status():
    """로드 상태 확인"""
    key = request.args.get("model", "gemma3")
    loaded = key in model_registry
    return jsonify({"model": key, "loaded": loaded})


@app.route("/api/classify", methods=["POST"])
def api_classify():
    """증상 분류 API"""
    data = request.get_json(force=True)
    symptoms = data.get("symptoms", "").strip()
    key = data.get("model", "gemma3")
    opt_level = int(data.get("opt_level", 0))

    if not symptoms:
        return jsonify({"error": "증상을 입력해주세요."}), 400

    if key not in model_registry:
        return jsonify({"error": f"모델이 로드되지 않았습니다: {key}. /api/load를 먼저 호출하세요."}), 503

    try:
        result = run_inference(key, symptoms, opt_level)
        parsed = parse_result(result["raw"])
        return jsonify({
            "success": True,
            "parsed": parsed,
            "raw": result["raw"],
            "input_tokens": result["input_tokens"],
            "output_tokens": result["output_tokens"],
            "elapsed": result["elapsed"],
            "opt_level": opt_level,
            "model": key,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/token-analysis", methods=["POST"])
def api_token_analysis():
    """토큰 최적화 분석 (모델 없이)"""
    from token_optimizer import analyze_optimization

    data = request.get_json(force=True)
    symptoms = data.get("symptoms", "").strip()

    if not symptoms:
        return jsonify({"error": "증상을 입력해주세요."}), 400

    # 현재 로드되어 활성화된 토크나이저가 있다면 실제 토큰 개수를 위해 가져옴
    active_tokenizer = None
    with model_lock:
        if model_registry:
            # 딕셔너리의 첫번째(단일 활성) 요소 튜플에서 tokenizer 추출
            _, active_tokenizer = next(iter(model_registry.values()))

    results = analyze_optimization(symptoms, tokenizer=active_tokenizer)
    # JSON 직렬화 가능하도록 변환
    out = {}
    for level, r in results.items():
        out[str(level)] = {
            "level_name": r["level_name"],
            "char_count": r["char_count"],
            "token_count": r["token_count"],
            "tokens_saved": r["tokens_saved"],
            "reduction_pct": r["reduction_pct"],
            "prompt": r["prompt"],
        }
    return jsonify(out)


@app.route("/api/batch-test", methods=["POST"])
def api_batch_test():
    """배치 테스트 (6개 질환)"""
    data = request.get_json(force=True)
    key = data.get("model", "gemma3")
    opt_level = int(data.get("opt_level", 0))

    if key not in model_registry:
        return jsonify({"error": "모델이 로드되지 않았습니다."}), 503

    test_cases = [
        {"disease": "감기", "symptoms": "며칠 전부터 목이 따끔거리더니 콧물이 나요. 열은 별로 없고 코가 좀 막혀요.", "expected_json": {"대표 질환": "감기", "근거 증상": ["목 따끔거림", "콧물", "코막힘"]}},
        {"disease": "독감", "symptoms": "어제부터 갑자기 열이 39도까지 올라가고 온몸이 쑤십니다. 오한이 심해요.", "expected_json": {"대표 질환": "독감", "근거 증상": ["고열(39도)", "전신 근육통", "오한"]}},
        {"disease": "코로나19", "symptoms": "음식 냄새를 전혀 못 맡겠고 맛도 안 느껴져요. 마른기침이 있습니다.", "expected_json": {"대표 질환": "코로나19", "근거 증상": ["후각 상실", "미각 상실", "마른기침"]}},
        {"disease": "알레르기 비염", "symptoms": "아침에 일어나면 재채기가 연속으로 나고 맑은 콧물이 줄줄 흘러요. 열은 없어요.", "expected_json": {"대표 질환": "알레르기 비염", "근거 증상": ["연속적인 재채기", "맑은 콧물"]}},
        {"disease": "축농증", "symptoms": "누런 콧물이 나오고 고개를 숙이면 광대뼈 쪽이 아파요. 콧물이 목 뒤로 넘어갑니다.", "expected_json": {"대표 질환": "축농증", "근거 증상": ["화농성(누런) 콧물", "안면부 압박통", "후비루"]}},
        {"disease": "기관지염", "symptoms": "감기는 나은 것 같은데 기침이 3주째 안 멈추고 가래가 끓어요. 숨 쉴 때 쌕쌕거려요.", "expected_json": {"대표 질환": "기관지염", "근거 증상": ["만성 기침(3주)", "가래", "천명음(쌕쌕거림)"]}},
    ]

    results = []
    for case in test_cases:
        try:
            r = run_inference(key, case["symptoms"], opt_level)
            parsed = parse_result(r["raw"])
            chat_text = parsed.get("_chat_text", "")
            
            # 로컬 RAGAS 평가 수행
            ragas_scores = {}
            if ragas_evaluator:
                ragas_scores = ragas_evaluator.evaluate_all(
                    question=case["symptoms"],
                    ground_truth_class=case["disease"],
                    ground_truth_json=case["expected_json"],
                    answer_text=chat_text,
                    parsed_json=parsed,
                )

            results.append({
                "expected": case["disease"],
                "symptoms": case["symptoms"],
                "parsed": parsed,
                "raw": r["raw"],
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "elapsed": round(r["elapsed"], 2),
                "opt_level": opt_level,
                "ragas": ragas_scores,
            })
        except Exception as e:
            results.append({"expected": case["disease"], "error": str(e)})

    return jsonify({"results": results, "model": key, "opt_level": opt_level})


if __name__ == "__main__":
    print("=" * 60)
    print("🏥 호흡기 질환 AI 분류 시스템 - 웹 서버")
    print("=" * 60)
    print("  URL: http://localhost:8081")
    print("  종료: Ctrl+C")
    print()
    app.run(host="0.0.0.0", port=8081, debug=False, threaded=True)
