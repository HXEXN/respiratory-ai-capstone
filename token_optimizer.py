"""
프롬프트 토큰 최적화 모듈
- 3단계 최적화 전략 (Original / Moderate / Aggressive)
- instruction 압축 + 증상 텍스트 정제
- 토큰 카운트 비교
- GPU / Mac 공용
"""

import re
import math
from typing import Dict, List, Tuple

try:
    from konlpy.tag import Okt
    # Okt 형태소 분석기 전역 로드 (LLMLingua 역할 수행)
    _okt = Okt()
except Exception as e:
    print(f"⚠️ Okt Initialization Failed (Java missing or konlpy error): {e}")
    _okt = None


# ============================================
# 1. Instruction 최적화 템플릿
# ============================================

INSTRUCTIONS = {
    0: (  # Level 0: Original
        "당신은 친절하고 전문적인 호흡기내과 AI 전문의입니다. 다음 두 단계를 반드시 순서대로 수행하세요:\n"
        "1. 먼저 환자의 증상에 대해 공감하고, 짧게 진단 소견이나 추가 질문을 1~2문장으로 자연스럽게 작성하세요.\n"
        "2. 그 후, **반드시 맨 마지막에** 아래의 정규 JSON 형식으로 분석 결과를 덧붙이고 다른 설명은 붙이지 마세요:\n"
        '{"대표 질환": "질환명", "상위 후보": ["후보1", "후보2", "후보3"], "근거 증상": ["증상1", "증상2"]}'
    ),
    1: (  # Level 1: Moderate (~30% 절감)
        "호흡기내과 의사로서 환자 증상에 대해 1~2줄로 짧은 소견/질문을 남긴 뒤, "
        "반드시 다음 JSON 템플릿만 덧붙이세요:\n"
        '{"대표 질환":"질환명", "상위 후보":["후보1","후보2"], "근거 증상":["증상1"]}'
    ),
    2: (  # Level 2: Aggressive (~50% 절감)
        '의사 소견 1줄 작성 후 이 JSON 구조 출력: {"대표 질환":"", "상위 후보":[], "근거 증상":[]}'
    ),
}


# ============================================
# 2. 불용어 / 필러 사전
# ============================================

FILLER_WORDS = [
    "좀", "약간", "조금", "그런데", "그래서", "근데", "뭔가", "아마",
    "것 같아요", "것 같습니다", "인 것 같아요", "인 것 같습니다",
    "하는 것 같아요", "하는 것 같습니다", "같은 느낌이에요",
    "사실", "솔직히", "아무래도", "혹시", "참고로", "참",
    "네", "예", "글쎄요", "저기", "있잖아요", "말이에요",
]

# 중복 증상 표현 정규화 매핑
SYMPTOM_NORMALIZE = {
    r"콧물이\s*나": "콧물",
    r"콧물이\s*흐[르를]": "콧물",
    r"콧물이\s*심[하해]": "심한 콧물",
    r"기침이\s*나": "기침",
    r"기침을\s*하": "기침",
    r"열이\s*나": "발열",
    r"열이\s*있": "발열",
    r"머리가\s*아[프파]": "두통",
    r"목이\s*아[프파]": "인후통",
    r"목이\s*따끔": "인후통",
    r"숨[이을]\s*쉬기[가가]\s*힘[들든]": "호흡곤란",
    r"숨[이을]\s*쉬기[가]?\s*답답": "호흡곤란",
    r"몸이\s*아[프파]": "전신통",
    r"온\s*몸이\s*(두드려\s*맞은\s*것\s*처럼\s*)?[쑤아파프]": "심한 전신통",
    
    # ── 추가: 주관적 강도/통증 묘사 의학 용어 매핑 ──
    r"열이\s*펄펄\s*끓[고는]*": "고열",
    r"열이\s*심[하해]": "고열",
    r"기운이\s*(하나도\s*)?없[고는어]*": "전신쇠약",
    r"목이\s*(찢어질\s*듯[이]*\s*)?아[프파]": "극심한 인후통",
    r"가슴이\s*(찢어질\s*듯[이]*\s*)?아[프파]": "극심한 흉통",
    r"미치[겠도록]\s*아[프파]": "극도의 통증",
}


# ============================================
# 3. 증상 텍스트 최적화
# ============================================

def remove_fillers(text: str) -> str:
    """불용어/필러 표현 제거"""
    for filler in FILLER_WORDS:
        text = text.replace(filler, "")
    # 연속 공백 정리
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def normalize_symptoms(text: str) -> str:
    """중복 증상 표현을 정규화"""
    for pattern, replacement in SYMPTOM_NORMALIZE.items():
        text = re.sub(pattern, replacement, text)
    return text


def remove_redundant_sentences(text: str) -> str:
    """중복된 문장/구절 제거"""
    sentences = re.split(r"[.。,，]\s*", text)
    seen = set()
    unique = []
    for s in sentences:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            unique.append(s)
    return ". ".join(unique)


def optimize_symptoms(text: str, level: int = 1) -> str:
    """
    증상 텍스트 최적화

    Args:
        text: 원본 증상 텍스트
        level: 최적화 수준 (0=원본, 1=중간, 2=공격적)

    Returns:
        최적화된 텍스트
    """
    if level == 0:
        return text

    # Level 1: 필러 제거 + 정규화
    result = remove_fillers(text)
    result = normalize_symptoms(result)
    result = remove_redundant_sentences(result)

    if level >= 2:
        # Level 2: LLMLingua 시뮬레이션 (형태소 분석 기반 품사 필터링 - 조사, 어미 등 제거)
        if _okt:
            # 품사 태깅 후 명사(Noun), 동사(Verb), 형용사(Adjective), 부사(Adverb) 등 핵심 의미어만 살림
            # 불필요한 조사(Josa), 어미(Eomi), 구두점(Punctuation) 등은 날려서 극단적 압축
            morphs = _okt.pos(result, stem=True)
            compressed_words = []
            for word, pos in morphs:
                if pos in ['Noun', 'Verb', 'Adjective', 'Adverb', 'Alpha', 'Number']:
                    compressed_words.append(word)
            result = " ".join(compressed_words)
        else:
            # 형태소 분석기 실패 시 Fallback 정규식 압축
            result = re.sub(r"(합니다|합니다|해요|이에요|입니다|습니다|어요|아요)", "", result)
            result = re.sub(r"(하고|되고|나고|지고|어서|아서)", ",", result)
            result = re.sub(r"[은는이가을를에의로와과]", " ", result) 
            
        result = re.sub(r"\s{2,}", " ", result).strip()
        result = re.sub(r",{2,}", ",", result)
        result = result.strip(",. ")

    return result


# ============================================
# 4. 프롬프트 구성
# ============================================

def build_prompt(symptoms: str, level: int = 0) -> str:
    """
    최적화 수준에 따라 프롬프트 구성

    Args:
        symptoms: 환자 증상 텍스트
        level: 최적화 수준 (0, 1, 2)

    Returns:
        구성된 프롬프트 텍스트 (user message content)
    """
    instruction = INSTRUCTIONS.get(level, INSTRUCTIONS[0])
    optimized_symptoms = optimize_symptoms(symptoms, level)

    if level == 0:
        return f"{instruction}\n\n환자 증상:\n{optimized_symptoms}"
    elif level == 1:
        return f"{instruction}\n\n증상: {optimized_symptoms}"
    else:
        return f"{instruction}\n{optimized_symptoms}"


# ============================================
# 5. 토큰 카운트 유틸리티
# ============================================

def count_tokens_approx(text: str) -> int:
    """
    근사 토큰 수 계산 (토크나이저 없이)
    한국어 기준: 대략 글자 수 × 0.7 (서브워드 고려)
    """
    # 영어 단어 수
    english_words = len(re.findall(r"[a-zA-Z]+", text))
    # 한국어 글자 수
    korean_chars = len(re.findall(r"[가-힣]", text))
    # 숫자 및 특수문자
    other = len(re.findall(r"[^a-zA-Z가-힣\s]", text))

    return int(english_words * 1.3 + korean_chars * 0.7 + other * 0.5)


def count_tokens_with_tokenizer(text: str, tokenizer) -> int:
    """토크나이저를 사용한 정확한 토큰 수 계산"""
    return len(tokenizer.encode(text))


# ============================================
# 6. 비교 분석
# ============================================

def analyze_optimization(symptoms: str, tokenizer=None) -> dict:
    """
    3단계 최적화 결과 비교 분석

    Args:
        symptoms: 원본 증상 텍스트
        tokenizer: (선택) 토크나이저 객체

    Returns:
        최적화 레벨별 비교 결과 딕셔너리
    """
    results = {}

    for level in [0, 1, 2]:
        prompt = build_prompt(symptoms, level)

        if tokenizer:
            token_count = count_tokens_with_tokenizer(prompt, tokenizer)
        else:
            token_count = count_tokens_approx(prompt)

        results[level] = {
            "level_name": ["Original", "Moderate", "Aggressive"][level],
            "prompt": prompt,
            "char_count": len(prompt),
            "token_count": token_count,
        }

    # 절감률 계산
    base_tokens = results[0]["token_count"]
    for level in [1, 2]:
        saved = base_tokens - results[level]["token_count"]
        ratio = (saved / base_tokens * 100) if base_tokens > 0 else 0
        results[level]["tokens_saved"] = saved
        results[level]["reduction_pct"] = round(ratio, 1)

    results[0]["tokens_saved"] = 0
    results[0]["reduction_pct"] = 0.0

    return results


def print_analysis(results: dict) -> None:
    """분석 결과 출력"""
    print("\n" + "=" * 60)
    print("📊 토큰 최적화 분석 결과")
    print("=" * 60)

    for level in [0, 1, 2]:
        r = results[level]
        print(f"\n--- Level {level}: {r['level_name']} ---")
        print(f"   글자 수: {r['char_count']}")
        print(f"   토큰 수: {r['token_count']}")
        if level > 0:
            print(f"   절감: {r['tokens_saved']}토큰 ({r['reduction_pct']}%)")
        print(f"   프롬프트: {r['prompt'][:80]}...")

    print("\n" + "=" * 60)


# ============================================
# 메인 (테스트용)
# ============================================

if __name__ == "__main__":
    import sys

    test_symptoms = [
        "며칠 전부터 목이 따끔거리더니 콧물이 나요. 열은 별로 없는데 코가 좀 맹맹해요.",
        "어제부터 갑자기 열이 펄펄 끓고 온몸이 두드려 맞은 것처럼 아파요. 오한이 들고 기운이 하나도 없습니다.",
        "음식 냄새도 안 나고 아무 맛도 안 느껴져요. 기침이 나면서 숨쉬기가 조금 답답합니다.",
    ]

    if "--test" in sys.argv:
        for symptoms in test_symptoms:
            results = analyze_optimization(symptoms)
            print(f"\n🩺 원본: {symptoms}")
            print_analysis(results)
    else:
        print("사용법: python token_optimizer.py --test")
        print("  증상 텍스트에 대한 3단계 토큰 최적화 비교 분석을 수행합니다.")
