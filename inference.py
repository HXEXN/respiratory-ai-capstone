"""
파인튜닝된 Gemma 3 모델 추론 스크립트 (Mac에서 실행)
- 양자화된 베이스 모델 + QLoRA 어댑터 로드 (또는 퓨즈 모델)
- 토큰 최적화 적용 (3단계)
- 대화형 인터페이스로 증상 입력 → 질환 분류 결과 출력
"""

import argparse
import json
import sys
import os

from mlx_lm import load, generate
from token_optimizer import build_prompt, analyze_optimization, print_analysis


# ============================================
# 모델 로드
# ============================================

def load_model(
    model_path: str = "models/gemma-3-4b-it-4bit",
    adapter_path: str = "adapters",
):
    """파인튜닝된 모델 로드"""
    print("🔄 모델 로드 중...")

    # 퓨즈된 모델 우선 탐색
    fused_paths = [
        "models/gemma3-fused",
        "models/medgemma-fused",
    ]
    for fused in fused_paths:
        if os.path.exists(fused):
            print(f"   ✨ 퓨즈 모델 발견: {fused}")
            model_path = fused
            adapter_path = None
            break

    if not os.path.exists(model_path):
        print(f"❌ 모델 경로를 찾을 수 없습니다: {model_path}")
        sys.exit(1)

    if adapter_path and not os.path.exists(adapter_path):
        print(f"⚠️  어댑터 경로를 찾을 수 없습니다: {adapter_path}")
        print("   베이스 모델만 사용합니다.")
        adapter_path = None

    model, tokenizer = load(
        model_path,
        adapter_path=adapter_path,
    )

    print("✅ 모델 로드 완료!")
    return model, tokenizer


# ============================================
# 추론
# ============================================

def classify_symptoms(
    model,
    tokenizer,
    symptoms: str,
    opt_level: int = 0,
    max_tokens: int = 512,
    temperature: float = 0.1,
) -> str:
    """
    증상 텍스트를 입력받아 질환 분류 수행

    Args:
        model: MLX 모델
        tokenizer: 토크나이저
        symptoms: 환자 증상 텍스트
        opt_level: 토큰 최적화 수준 (0, 1, 2)
        max_tokens: 최대 생성 토큰 수
        temperature: 생성 온도 (낮을수록 결정적)

    Returns:
        모델의 분류 결과 (JSON 형식 문자열)
    """
    # 토큰 최적화 적용된 프롬프트 구성
    user_content = build_prompt(symptoms, opt_level)

    messages = [
        {"role": "user", "content": user_content},
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )

    # 토큰 수 계산
    input_tokens = len(tokenizer.encode(prompt))

    # 생성
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        verbose=False,
    )

    output_tokens = len(tokenizer.encode(response))

    return response, input_tokens, output_tokens


# ============================================
# 결과 출력
# ============================================

def format_result(response: str, input_tokens: int = 0, output_tokens: int = 0, opt_level: int = 0) -> None:
    """결과를 보기 좋게 포맷팅하여 출력"""
    print("\n" + "=" * 50)
    print("📋 분류 결과")
    print("=" * 50)

    try:
        # JSON 파싱 시도
        result = json.loads(response.strip())
        print(f"  🏥 대표 질환: {result.get('대표 질환', 'N/A')}")
        print(f"  📊 상위 후보: {', '.join(result.get('상위 후보', []))}")
        print(f"  🔍 근거 증상: {', '.join(result.get('근거 증상', []))}")
    except json.JSONDecodeError:
        # JSON 파싱 실패시 원본 출력
        print(f"  모델 응답:\n  {response}")

    if input_tokens or output_tokens:
        print(f"\n  📊 토큰: 입력 {input_tokens} / 출력 {output_tokens} (최적화 L{opt_level})")

    print("=" * 50)


# ============================================
# 실행 모드
# ============================================

def interactive_mode(model, tokenizer, opt_level: int = 0):
    """대화형 추론 모드"""
    print()
    print("=" * 60)
    print("🏥 호흡기 질환 AI 분류 시스템")
    print("=" * 60)
    print("증상을 자유롭게 입력하세요.")
    print(f"토큰 최적화 수준: Level {opt_level}")
    print("종료하려면 'quit' 또는 'q'를 입력하세요.")
    print()

    while True:
        try:
            symptoms = input("🩺 환자 증상 입력: ").strip()

            if symptoms.lower() in ("quit", "q", "exit", "종료"):
                print("👋 프로그램을 종료합니다.")
                break

            if not symptoms:
                print("⚠️  증상을 입력해주세요.\n")
                continue

            print("🔄 분석 중...")
            response, in_tok, out_tok = classify_symptoms(
                model, tokenizer, symptoms, opt_level=opt_level
            )
            format_result(response, in_tok, out_tok, opt_level)
            print()

        except KeyboardInterrupt:
            print("\n👋 프로그램을 종료합니다.")
            break
        except Exception as e:
            print(f"❌ 오류 발생: {e}\n")


def batch_test(model, tokenizer, opt_level: int = 0):
    """테스트 케이스 일괄 실행"""
    test_cases = [
        "며칠 전부터 목이 따끔거리더니 콧물이 나요. 열은 별로 없고 코가 좀 막혀요.",
        "어제부터 갑자기 열이 39도까지 올라가고 온몸이 쑤십니다. 오한이 심해요.",
        "음식 냄새를 전혀 못 맡겠고 맛도 안 느껴져요. 마른기침이 있습니다.",
        "아침에 일어나면 재채기가 연속으로 나고 맑은 콧물이 줄줄 흘러요. 열은 없어요.",
        "누런 콧물이 나오고 고개를 숙이면 광대뼈 쪽이 아파요. 콧물이 목 뒤로 넘어갑니다.",
        "감기는 나은 것 같은데 기침이 3주째 안 멈추고 가래가 끓어요. 숨 쉴 때 쌕쌕거려요.",
    ]

    print("\n" + "=" * 60)
    print(f"🧪 일괄 테스트 실행 (6개 질환 각 1건, 최적화 L{opt_level})")
    print("=" * 60)

    for i, case in enumerate(test_cases, 1):
        print(f"\n--- 테스트 {i}/6 ---")
        print(f"📝 입력 증상: {case}")
        print("🔄 분석 중...")
        response, in_tok, out_tok = classify_symptoms(
            model, tokenizer, case, opt_level=opt_level
        )
        format_result(response, in_tok, out_tok, opt_level)

    print("\n✅ 일괄 테스트 완료!")


def token_analysis_mode():
    """토큰 최적화 분석 모드 (모델 로드 없이)"""
    test_symptoms = [
        "며칠 전부터 목이 따끔거리더니 콧물이 나요. 열은 별로 없는데 코가 좀 맹맹해요.",
        "어제부터 갑자기 열이 펄펄 끓고 온몸이 두드려 맞은 것처럼 아파요.",
        "음식 냄새도 안 나고 아무 맛도 안 느껴져요. 기침이 나면서 숨쉬기가 조금 답답합니다.",
    ]

    for symptoms in test_symptoms:
        print(f"\n🩺 원본: {symptoms}")
        results = analyze_optimization(symptoms)
        print_analysis(results)


# ============================================
# 메인
# ============================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="호흡기 질환 AI 분류 시스템")
    parser.add_argument(
        "--test", action="store_true",
        help="일괄 테스트 모드",
    )
    parser.add_argument(
        "--optimize", type=int, default=0, choices=[0, 1, 2],
        help="토큰 최적화 수준 (0=원본, 1=중간, 2=공격적)",
    )
    parser.add_argument(
        "--token-analysis", action="store_true",
        help="토큰 최적화 분석 모드 (모델 로드 없이)",
    )
    parser.add_argument(
        "--model-path", type=str, default="models/gemma-3-4b-it-4bit",
        help="모델 경로",
    )
    parser.add_argument(
        "--adapter-path", type=str, default="adapters",
        help="어댑터 경로",
    )

    args = parser.parse_args()

    # 토큰 분석 모드 (모델 불필요)
    if args.token_analysis:
        token_analysis_mode()
        sys.exit(0)

    # 모델 로드
    model, tokenizer = load_model(args.model_path, args.adapter_path)

    if args.test:
        batch_test(model, tokenizer, opt_level=args.optimize)
    else:
        interactive_mode(model, tokenizer, opt_level=args.optimize)
