"""
⚠️ 이 스크립트는 Mac에서 직접 학습을 실행하지 않습니다.
GPU 서버에서 train_gpu.py를 사용하세요.

GPU 학습 방법:
  1. GPU 서버에서: pip install -r requirements_gpu.txt
  2. Gemma 3 학습: python train_gpu.py --model gemma3
  3. MedGemma 학습: python train_gpu.py --model medgemma
  4. 비교 평가:    python evaluate.py

Mac 추론 방법:
  1. GPU에서 학습된 어댑터를 adapters/ 폴더에 복사
  2. 어댑터 변환: python convert_and_fuse.py
  3. 추론 실행:   python inference.py
"""

import sys


def main():
    print("=" * 60)
    print("⚠️  학습은 GPU 서버에서 실행해야 합니다.")
    print("=" * 60)
    print()
    print("이 프로젝트는 GPU 서버 학습 + Mac 추론 하이브리드 구조입니다.")
    print()
    print("📋 GPU 서버에서 실행할 명령:")
    print()
    print("  # 1. 의존성 설치")
    print("  pip install -r requirements_gpu.txt")
    print()
    print("  # 2. Gemma 3 QLoRA 학습")
    print("  python train_gpu.py --model gemma3")
    print()
    print("  # 3. MedGemma QLoRA 학습")
    print("  python train_gpu.py --model medgemma")
    print()
    print("  # 4. 4모델 비교 평가")
    print("  python evaluate.py")
    print()
    print("📋 Mac에서 실행할 명령:")
    print()
    print("  # 1. 어댑터 파일을 Mac으로 복사")
    print("  # adapters/gemma3/, adapters/medgemma/")
    print()
    print("  # 2. 어댑터 → MLX 변환")
    print("  python convert_and_fuse.py")
    print()
    print("  # 3. 추론")
    print("  python inference.py")
    print("  python inference.py --optimize 1  # 토큰 최적화")
    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
