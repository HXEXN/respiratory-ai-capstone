"""
4개 모델 비교 평가 스크립트 (GPU 서버용)
- Gemma 3 Base (파인튜닝 없음)
- Gemma 3 + QLoRA
- MedGemma 4B Base (파인튜닝 없음)
- MedGemma 4B + QLoRA
- 평가 지표: Accuracy, Precision, Recall, F1, JSON 준수율, Latency, 토큰 수
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import torch
import yaml
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# [PPT 연동: 04. Main: Evaluation Strategies (scikit-learn)]
# - Accuracy: (TP + TN) / (TP + TN + FP + FN) 
# - Precision: TP / (TP + FP)
# - Recall: TP / (TP + FN)
# - F1-Score: 2 * (Precision * Recall) / (Precision + Recall)

from token_optimizer import INSTRUCTIONS, optimize_symptoms, build_prompt


# ============================================
# 설정
# ============================================

DISEASES = ["감기", "독감", "코로나19", "알레르기 비염", "축농증", "기관지염"]

MODELS_CONFIG = {
    "gemma3_base": {
        "model_id": "google/gemma-3-4b-it",
        "adapter_path": None,
        "display_name": "Gemma 3 (Vanilla)",
    },
    "gemma3_qlora": {
        "model_id": "google/gemma-3-4b-it",
        "adapter_path": "adapters/gemma3",
        "display_name": "Gemma 3 + Medical QLoRA",
    },
    "medgemma_base": {
        "model_id": "google/medgemma-4b-it",
        "adapter_path": None,
        "display_name": "MedGemma 4B (Baseline)",
    },
}


# ============================================
# 모델 로드
# ============================================

def load_model(model_id: str, adapter_path: str = None, hf_token: str = None):
    """모델 로드 (4-bit 양자화 + 선택적 어댑터)"""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, token=hf_token
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        token=hf_token,
    )

    # 어댑터 로드
    if adapter_path and os.path.exists(adapter_path):
        print(f"   🔗 어댑터 로드: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


# ============================================
# 추론
# ============================================

def generate_response(
    model, tokenizer, symptoms: str, opt_level: int = 0,
    max_tokens: int = 512, temperature: float = 0.1,
) -> tuple:
    """
    증상으로부터 질환 분류 응답 생성

    Returns:
        (응답 텍스트, 추론 시간, 입력 토큰 수, 출력 토큰 수)
    """
    user_content = build_prompt(symptoms, opt_level)
    messages = [{"role": "user", "content": user_content}]

    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

    start_time = time.time()

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=(temperature > 0),
            pad_token_id=tokenizer.pad_token_id,
        )

    elapsed = time.time() - start_time

    # 생성된 토큰만 추출
    generated_ids = outputs[0][input_tokens:]
    output_tokens = len(generated_ids)
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response, elapsed, input_tokens, output_tokens


# ============================================
# JSON 파싱 & 평가
# ============================================

def parse_response(response: str) -> dict:
    """응답에서 JSON 파싱 시도"""
    try:
        # 직접 파싱
        return json.loads(response.strip())
    except json.JSONDecodeError:
        pass

    # JSON 블록 추출 시도
    import re
    json_match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    return None


def extract_ground_truth(example: dict) -> str:
    """테스트 데이터에서 정답 질환 추출"""
    messages = example.get("messages", [])
    for msg in messages:
        if msg["role"] == "assistant":
            try:
                result = json.loads(msg["content"])
                return result.get("대표 질환", "")
            except json.JSONDecodeError:
                return ""
    return ""


def extract_symptoms(example: dict) -> str:
    """테스트 데이터에서 증상 텍스트 추출"""
    messages = example.get("messages", [])
    for msg in messages:
        if msg["role"] == "user":
            content = msg["content"]
            # "환자 증상:" 이후 텍스트 추출
            if "환자 증상:" in content:
                return content.split("환자 증상:")[-1].strip()
            return content
    return ""


# ============================================
# 평가 실행
# ============================================

def evaluate_model(
    model, tokenizer, test_data: list, model_name: str,
    opt_level: int = 0,
) -> dict:
    """단일 모델 평가"""
    print(f"\n📊 {model_name} 평가 중... (opt_level={opt_level})")

    y_true = []
    y_pred = []
    json_valid = 0
    total_latency = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    details = []

    for i, example in enumerate(test_data):
        symptoms = extract_symptoms(example)
        ground_truth = extract_ground_truth(example)

        if not symptoms or not ground_truth:
            continue

        response, latency, in_tokens, out_tokens = generate_response(
            model, tokenizer, symptoms, opt_level=opt_level
        )

        total_latency += latency
        total_input_tokens += in_tokens
        total_output_tokens += out_tokens

        # JSON 파싱
        parsed = parse_response(response)
        if parsed:
            json_valid += 1
            predicted = parsed.get("대표 질환", "")
        else:
            predicted = ""

        y_true.append(ground_truth)
        y_pred.append(predicted)

        details.append({
            "index": i,
            "symptoms": symptoms[:80] + "...",
            "ground_truth": ground_truth,
            "predicted": predicted,
            "correct": ground_truth == predicted,
            "latency": round(latency, 3),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "json_valid": parsed is not None,
        })

        # 진행 상황
        if (i + 1) % 10 == 0:
            print(f"   {i + 1}/{len(test_data)} 완료...")

    n = len(y_true)
    if n == 0:
        print("   ⚠️  평가할 데이터가 없습니다.")
        return {}

    # 지표 계산 [Slide: scikit-learn 기반 4가지 예측 판별 기준 반영]
    # Accuracy: 전체 케이스 중 정답 적중 비율
    accuracy = accuracy_score(y_true, y_pred)

    # Precision, Recall, F1 (macro 평균): TP, FP, FN 기반으로 각 클래스별 스코어 통합 조화평균
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=DISEASES, average="macro", zero_division=0
    )

    # 질환별 상세
    per_class = classification_report(
        y_true, y_pred, labels=DISEASES, output_dict=True, zero_division=0
    )

    # 혼동 행렬
    cm = confusion_matrix(y_true, y_pred, labels=DISEASES)

    result = {
        "model_name": model_name,
        "opt_level": opt_level,
        "total_samples": n,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_macro": round(f1, 4),
        "json_compliance": round(json_valid / n, 4),
        "avg_latency": round(total_latency / n, 3),
        "avg_input_tokens": round(total_input_tokens / n, 1),
        "avg_output_tokens": round(total_output_tokens / n, 1),
        "per_class": {
            disease: {
                "precision": round(per_class.get(disease, {}).get("precision", 0), 4),
                "recall": round(per_class.get(disease, {}).get("recall", 0), 4),
                "f1": round(per_class.get(disease, {}).get("f1-score", 0), 4),
            }
            for disease in DISEASES
        },
        "confusion_matrix": cm.tolist(),
        "details": details,
    }

    print(f"   ✅ 완료! Accuracy: {accuracy:.2%}, F1: {f1:.4f}")
    return result


# ============================================
# 레포트 생성
# ============================================

def generate_report(all_results: list, output_dir: str = "results"):
    """마크다운 평가 보고서 생성"""
    os.makedirs(output_dir, exist_ok=True)

    # JSON 결과 저장
    json_path = os.path.join(output_dir, "evaluation_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        # details를 제외한 요약만 저장 (파일 크기 절약)
        summary = [{k: v for k, v in r.items() if k != "details"} for r in all_results]
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 마크다운 보고서
    md_path = os.path.join(output_dir, "evaluation_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 🏥 호흡기 질환 AI 분류 — 모델 비교 평가 보고서\n\n")
        f.write(f"> 생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 전체 요약 표
        f.write("## 📊 전체 성능 비교\n\n")
        f.write("| 모델 | Accuracy | F1 (macro) | Precision | Recall | JSON 준수 | Avg Latency | Avg In Tokens | Avg Out Tokens |\n")
        f.write("|------|----------|------------|-----------|--------|-----------|-------------|---------------|----------------|\n")

        for r in all_results:
            opt_label = f" (Opt L{r['opt_level']})" if r.get("opt_level", 0) > 0 else ""
            f.write(
                f"| {r['model_name']}{opt_label} "
                f"| {r['accuracy']:.2%} "
                f"| {r['f1_macro']:.4f} "
                f"| {r['precision']:.4f} "
                f"| {r['recall']:.4f} "
                f"| {r['json_compliance']:.2%} "
                f"| {r['avg_latency']:.2f}s "
                f"| {r['avg_input_tokens']:.0f} "
                f"| {r['avg_output_tokens']:.0f} |\n"
            )

        # 질환별 상세
        f.write("\n## 📋 질환별 F1-Score\n\n")
        f.write("| 질환 |")
        for r in all_results:
            opt_label = f" (L{r['opt_level']})" if r.get("opt_level", 0) > 0 else ""
            f.write(f" {r['model_name']}{opt_label} |")
        f.write("\n|------|" + "------|" * len(all_results) + "\n")

        for disease in DISEASES:
            f.write(f"| {disease} |")
            for r in all_results:
                f1 = r["per_class"].get(disease, {}).get("f1", 0)
                f.write(f" {f1:.4f} |")
            f.write("\n")

        # 혼동 행렬 (첫 번째 결과만)
        f.write("\n## 🔀 혼동 행렬 (Best Model)\n\n")
        best = max(all_results, key=lambda x: x["f1_macro"])
        f.write(f"**{best['model_name']}** (F1: {best['f1_macro']:.4f})\n\n")
        f.write("| 예측 → |")
        for d in DISEASES:
            f.write(f" {d} |")
        f.write("\n|--------|" + "------|" * len(DISEASES) + "\n")
        for i, disease in enumerate(DISEASES):
            f.write(f"| **{disease}** |")
            for j in range(len(DISEASES)):
                f.write(f" {best['confusion_matrix'][i][j]} |")
            f.write("\n")

        f.write(f"\n---\n\n")
        f.write(f"평가 데이터: `data/test.jsonl`\n")

    print(f"\n📄 보고서 저장: {md_path}")
    print(f"📄 결과 데이터: {json_path}")

    # 혼동 행렬 시각화 (matplotlib 사용 가능시)
    try:
        save_confusion_matrix(all_results, output_dir)
    except ImportError:
        print("   ⚠️  matplotlib 없음 — 혼동 행렬 이미지 생략")


def save_confusion_matrix(all_results: list, output_dir: str):
    """혼동 행렬 시각화 저장"""
    import matplotlib.pyplot as plt
    import seaborn as sns

    n_models = len(all_results)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    for ax, result in zip(axes, all_results):
        cm = np.array(result["confusion_matrix"])
        opt_label = f" (L{result['opt_level']})" if result.get("opt_level", 0) > 0 else ""
        title = f"{result['model_name']}{opt_label}\nF1: {result['f1_macro']:.4f}"

        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=DISEASES, yticklabels=DISEASES,
            ax=ax
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 혼동 행렬 이미지: {path}")


# ============================================
# 메인
# ============================================

def main():
    parser = argparse.ArgumentParser(description="4모델 비교 평가")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma3_base", "gemma3_qlora", "medgemma_base", "medgemma_qlora"],
        choices=list(MODELS_CONFIG.keys()),
        help="평가할 모델 목록",
    )
    parser.add_argument(
        "--test-data", type=str, default="data/test.jsonl",
        help="테스트 데이터 경로",
    )
    parser.add_argument(
        "--opt-levels", nargs="+", type=int, default=[0],
        help="토큰 최적화 수준 (0, 1, 2)",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="최대 평가 샘플 수 (디버그용)",
    )
    parser.add_argument(
        "--hf-token", type=str, default=None,
        help="HuggingFace 접근 토큰",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="결과 저장 경로",
    )

    args = parser.parse_args()

    # 테스트 데이터 로드
    if not os.path.exists(args.test_data):
        print(f"❌ 테스트 데이터를 찾을 수 없습니다: {args.test_data}")
        print("   먼저 다음 명령을 실행하세요:")
        print("   python prepare_data.py")
        sys.exit(1)

    test_data = []
    with open(args.test_data, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                test_data.append(json.loads(line))

    if args.max_samples:
        test_data = test_data[:args.max_samples]

    print("=" * 60)
    print("🧪 호흡기 질환 AI — 모델 비교 평가")
    print("=" * 60)
    print(f"   테스트 데이터: {len(test_data)}건")
    print(f"   평가 모델: {', '.join(args.models)}")
    print(f"   최적화 수준: {args.opt_levels}")
    print()

    all_results = []

    for model_key in args.models:
        config = MODELS_CONFIG[model_key]
        print(f"\n{'='*60}")
        print(f"🔄 {config['display_name']} 로드 중...")

        # 어댑터 경로 체크
        if config["adapter_path"] and not os.path.exists(config["adapter_path"]):
            print(f"   ⚠️  어댑터 없음: {config['adapter_path']} — 건너뜁니다.")
            continue

        model, tokenizer = load_model(
            config["model_id"], config["adapter_path"], args.hf_token
        )

        for opt_level in args.opt_levels:
            result = evaluate_model(
                model, tokenizer, test_data,
                config["display_name"], opt_level=opt_level,
            )
            if result:
                all_results.append(result)

        # 메모리 해제
        del model, tokenizer
        torch.cuda.empty_cache()

    # 보고서 생성
    if all_results:
        generate_report(all_results, args.output_dir)
    else:
        print("\n❌ 평가 결과가 없습니다.")


if __name__ == "__main__":
    main()
