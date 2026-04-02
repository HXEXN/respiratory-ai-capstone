"""
호흡기 질환 6종 학습 데이터셋 생성 스크립트
- 감기, 독감, 코로나19, 알레르기 비염, 축농증, 기관지염
- 의학 가이드라인 기반 증상 데이터베이스
- 총 600건 (질환당 100건) 생성
"""

import json
import random
import os

# 1. 의학 가이드라인 기반 증상 데이터베이스 (질병관리청, 각 의학회 참조)
disease_db = {
    "감기": {
        "core": ["콧물", "코막힘", "인후염", "목 통증", "가벼운 기침"],
        "sub": ["미열", "가벼운 두통", "재채기", "점진적 증상 발현"],
        "expressions": [
            "며칠 전부터 목이 따끔거리더니 콧물이 나요",
            "열은 별로 없는데 코가 맹맹해요",
        ],
        "candidates": ["감기", "알레르기 비염", "독감"],
    },
    "독감": {
        "core": ["38도 이상의 고열", "심한 근육통", "전신 관절통", "오한"],
        "sub": ["동시다발적 증상 발현", "극심한 피로감", "마른기침", "두통"],
        "expressions": [
            "어제부터 갑자기 열이 펄펄 끓고 온몸이 두드려 맞은 것처럼 아파요",
            "오한이 들고 기운이 하나도 없습니다",
        ],
        "candidates": ["독감", "코로나19", "감기"],
    },
    "코로나19": {
        "core": ["후각 상실", "미각 상실", "마른기침", "호흡곤란(숨가쁨)"],
        "sub": ["발열", "피로감", "근육통", "설사"],
        "expressions": [
            "음식 냄새도 안 나고 아무 맛도 안 느껴져요",
            "기침이 나면서 숨쉬기가 조금 답답합니다",
        ],
        "candidates": ["코로나19", "독감", "기관지염"],
    },
    "알레르기 비염": {
        "core": ["발작적인 연속 재채기", "맑은 콧물", "코 가려움", "눈 가려움"],
        "sub": ["아침에 증상 악화", "눈 밑 색소침착", "발열 없음", "코 문지름"],
        "expressions": [
            "아침에 일어나면 재채기가 연달아 나고 콧물이 물처럼 흘러요",
            "눈이랑 코 안쪽이 너무 가려워요",
        ],
        "candidates": ["알레르기 비염", "감기", "축농증"],
    },
    "축농증": {
        "core": [
            "누런 콧물",
            "화농성 비루",
            "안면부 압박감(광대뼈 통증)",
            "후비루(목 뒤로 넘어가는 콧물)",
        ],
        "sub": ["코막힘", "윗니 치통", "입 냄새", "두통"],
        "expressions": [
            "누런 콧물이 계속 나고 고개를 숙이면 광대뼈 쪽 얼굴이 쏟아질 듯 아파요",
            "콧물이 자꾸 목 뒤로 넘어가서 불쾌해요",
        ],
        "candidates": ["축농증", "감기", "알레르기 비염"],
    },
    "기관지염": {
        "core": [
            "3주 이내의 발작적 기침",
            "화농성 가래",
            "천명음(쌕쌕거림)",
            "흉부 통증",
        ],
        "sub": ["가슴 답답함", "콧물/코막힘은 적음", "미열"],
        "expressions": [
            "감기는 다 나은 것 같은데 가래 끓는 기침이 안 멈춰요",
            "기침을 하도 해서 가슴이 다 아프고 숨 쉴 때 쌕쌕 소리가 납니다",
        ],
        "candidates": ["기관지염", "감기", "코로나19"],
    },
}

# 2. 발화 템플릿
templates = {
    "easy": [
        "최근 {c1} 증상이 뚜렷하고, {e1}.",
        "{e1}. {c1}과 {c2} 증상이 주를 이룹니다.",
    ],
    "medium": [
        "며칠 전부터 {c1}이 시작되었고 {s1}도 동반됩니다. 특히 {e1}.",
        "기본적으로 {s1}이 나타나며, 지금은 {c1}과 {c2} 때문에 힘듭니다. {e1}.",
    ],
    "hard": [
        "처음엔 단순 {s1}인 줄 알았는데, {c1}이 심해지고 {e1}. {c2} 증상까지 겹쳐서 구분이 어렵습니다.",
        "{c1}이 계속되면서 {s1}에 더해 {e1}. 유사한 증상인 {c2}도 나타납니다.",
    ],
}


def generate_dataset(output_path: str = "medical_guideline_respiratory_600.jsonl", seed: int = 42):
    """데이터셋 생성 메인 함수"""
    random.seed(seed)
    dataset = []

    instruction_text = (
        "다음 환자의 증상을 바탕으로 가장 가능성 있는 대표 질환 1개, "
        "상위 후보 질환 3개, 그리고 판단의 근거가 된 핵심 증상 2~3개를 "
        "JSON 형식으로 분류하시오."
    )

    # 3. 데이터 증강 실행 (질환당 100건, 총 600건)
    for disease, info in disease_db.items():
        core_sym = info["core"]
        sub_sym = info["sub"]
        exprs = info["expressions"]
        candidates = info["candidates"]

        for _ in range(100):
            prob = random.random()
            c_samples = random.sample(core_sym, min(2, len(core_sym)))
            s_samples = random.sample(sub_sym, min(1, len(sub_sym)))
            e_sample = random.choice(exprs)

            if prob < 0.3:  # Easy (핵심 증상 위주)
                text = random.choice(templates["easy"]).format(
                    c1=c_samples[0], c2=c_samples[1], e1=e_sample
                )
                evidence = c_samples
            elif prob < 0.6:  # Medium (핵심 + 부수 증상)
                text = random.choice(templates["medium"]).format(
                    c1=c_samples[0],
                    c2=c_samples[1],
                    s1=s_samples[0],
                    e1=e_sample,
                )
                evidence = c_samples + s_samples
            else:  # Hard (진단이 헷갈리는 양상)
                text = random.choice(templates["hard"]).format(
                    c1=c_samples[0],
                    c2=c_samples[1],
                    s1=s_samples[0],
                    e1=e_sample,
                )
                evidence = c_samples + s_samples

            output_dict = {
                "대표 질환": disease,
                "상위 후보": candidates,
                "근거 증상": evidence,
            }

            dataset.append(
                {
                    "instruction": instruction_text,
                    "input": text,
                    "output": json.dumps(output_dict, ensure_ascii=False),
                }
            )

    random.shuffle(dataset)

    # 출력 디렉토리 생성
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ 데이터셋 생성 완료: {output_path}")
    print(f"   총 {len(dataset)}건 (질환당 100건 × 6개 질환)")
    return dataset


if __name__ == "__main__":
    generate_dataset()
