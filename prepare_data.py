"""
MLX 학습 형식으로 데이터 변환 스크립트
- instruction/input/output 형식 → MLX chat messages 형식으로 변환
- Gemma 3의 user/model 역할 형식 사용 (system role 미지원)
- 70/15/15 비율로 train/valid/test 분할
"""

import json
import os
import random


def convert_to_chat_format(item: dict) -> dict:
    """
    instruction/input/output 형식을 MLX chat messages 형식으로 변환
    Gemma 3은 system role을 지원하지 않으므로
    instruction을 user 메시지에 포함시킴
    """
    # user 메시지: instruction + 환자 증상
    user_content = f"{item['instruction']}\n\n환자 증상:\n{item['input']}"

    # assistant(model) 응답: JSON 분류 결과
    assistant_content = item["output"]

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def prepare_data(
    input_path: str = "medical_guideline_respiratory_600.jsonl",
    output_dir: str = "data",
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    seed: int = 42,
):
    """데이터 변환 및 train/valid/test 분할"""
    random.seed(seed)

    # 원본 데이터 로드
    data = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    print(f"📂 원본 데이터 로드: {len(data)}건")

    # MLX chat format으로 변환
    converted = [convert_to_chat_format(item) for item in data]

    # 셔플 후 분할
    random.shuffle(converted)
    n = len(converted)
    train_end = int(n * train_ratio)
    valid_end = int(n * (train_ratio + valid_ratio))

    train_data = converted[:train_end]
    valid_data = converted[train_end:valid_end]
    test_data = converted[valid_end:]

    # 출력 디렉토리 생성
    os.makedirs(output_dir, exist_ok=True)

    # train.jsonl 저장
    train_path = os.path.join(output_dir, "train.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # valid.jsonl 저장
    valid_path = os.path.join(output_dir, "valid.jsonl")
    with open(valid_path, "w", encoding="utf-8") as f:
        for item in valid_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # test.jsonl 저장
    test_path = os.path.join(output_dir, "test.jsonl")
    with open(test_path, "w", encoding="utf-8") as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ 데이터 변환 완료!")
    print(f"   학습 데이터: {train_path} ({len(train_data)}건)")
    print(f"   검증 데이터: {valid_path} ({len(valid_data)}건)")
    print(f"   평가 데이터: {test_path} ({len(test_data)}건)")

    # 샘플 출력
    print(f"\n📋 변환 샘플 (첫 번째 항목):")
    print(json.dumps(train_data[0], ensure_ascii=False, indent=2))

    return train_data, valid_data, test_data


if __name__ == "__main__":
    prepare_data()
