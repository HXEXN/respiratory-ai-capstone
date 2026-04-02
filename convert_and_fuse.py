"""
PyTorch LoRA 어댑터 → MLX 변환 스크립트 (Mac에서 실행)
- GPU에서 학습한 어댑터를 MLX 포맷으로 변환
- 베이스 모델 + 어댑터 퓨즈하여 로컬 추론 가능하게 변환
"""

import argparse
import os
import sys
import subprocess


def convert_base_model(
    hf_model_id: str,
    output_path: str,
    quantize: bool = True,
    q_bits: int = 4,
):
    """
    HuggingFace 모델을 MLX 형식으로 변환

    Args:
        hf_model_id: HuggingFace 모델 ID
        output_path: MLX 모델 저장 경로
        quantize: 양자화 여부
        q_bits: 양자화 비트 수
    """
    if os.path.exists(output_path):
        print(f"⚠️  이미 변환된 모델 존재: {output_path}")
        print("   기존 모델을 사용합니다.")
        return

    print(f"🔄 베이스 모델 MLX 변환 시작...")
    print(f"   소스: {hf_model_id}")
    print(f"   저장: {output_path}")
    print(f"   양자화: {'4-bit' if quantize else '없음'}")

    cmd = [
        sys.executable, "-m", "mlx_lm.convert",
        "--hf-path", hf_model_id,
        "--mlx-path", output_path,
    ]

    if quantize:
        cmd.extend(["-q", "--q-bits", str(q_bits)])

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode == 0:
        print(f"✅ 베이스 모델 변환 완료: {output_path}")
    else:
        print(f"❌ 변환 실패 (exit code: {result.returncode})")
        sys.exit(1)


def fuse_adapter(
    mlx_model_path: str,
    adapter_path: str,
    output_path: str,
    hf_model_id: str = None,
):
    """
    MLX 베이스 모델 + LoRA 어댑터 퓨즈

    Args:
        mlx_model_path: MLX 형식 베이스 모델 경로
        adapter_path: LoRA 어댑터 경로
        output_path: 퓨즈된 모델 저장 경로
        hf_model_id: 원본 HuggingFace 모델 ID (config 참조용)
    """
    if not os.path.exists(adapter_path):
        print(f"❌ 어댑터 경로를 찾을 수 없습니다: {adapter_path}")
        sys.exit(1)

    print(f"🔄 어댑터 퓨즈 시작...")
    print(f"   베이스 모델: {mlx_model_path}")
    print(f"   어댑터: {adapter_path}")
    print(f"   저장: {output_path}")

    cmd = [
        sys.executable, "-m", "mlx_lm.fuse",
        "--model", mlx_model_path,
        "--adapter-path", adapter_path,
        "--save-path", output_path,
    ]

    if hf_model_id:
        cmd.extend(["--hf-path", hf_model_id])

    result = subprocess.run(cmd, capture_output=False, text=True)

    if result.returncode == 0:
        print(f"✅ 어댑터 퓨즈 완료: {output_path}")
    else:
        print(f"❌ 퓨즈 실패 (exit code: {result.returncode})")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="PyTorch LoRA 어댑터 → MLX 변환 (Mac에서 실행)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemma3",
        choices=["gemma3", "medgemma", "both"],
        help="변환할 모델 (gemma3, medgemma, both)",
    )
    parser.add_argument(
        "--no-quantize",
        action="store_true",
        help="양자화 없이 변환",
    )

    args = parser.parse_args()

    models = {
        "gemma3": {
            "hf_id": "google/gemma-3-4b-it",
            "mlx_base": "models/gemma-3-4b-it-4bit",
            "adapter": "adapters/gemma3",
            "fused": "models/gemma3-fused",
        },
        "medgemma": {
            "hf_id": "google/medgemma-4b-it",
            "mlx_base": "models/medgemma-4b-it-4bit",
            "adapter": "adapters/medgemma",
            "fused": "models/medgemma-fused",
        },
    }

    targets = ["gemma3", "medgemma"] if args.model == "both" else [args.model]

    for target in targets:
        cfg = models[target]

        print()
        print("=" * 60)
        print(f"🔧 {target.upper()} 모델 변환")
        print("=" * 60)

        # Step 1: 베이스 모델 변환
        convert_base_model(
            cfg["hf_id"], cfg["mlx_base"],
            quantize=not args.no_quantize,
        )

        # Step 2: 어댑터 퓨즈 (어댑터가 있는 경우만)
        if os.path.exists(cfg["adapter"]):
            fuse_adapter(
                cfg["mlx_base"], cfg["adapter"],
                cfg["fused"], cfg["hf_id"],
            )
        else:
            print(f"   ⚠️  어댑터 없음 ({cfg['adapter']}) — 퓨즈 건너뜀")
            print("   GPU에서 학습 후 어댑터 파일을 복사하세요.")

    print()
    print("=" * 60)
    print("✅ 변환 완료!")
    print()
    print("   추론 실행:")
    print("   python inference.py")
    print("   python inference.py --optimize 1")
    print("=" * 60)


if __name__ == "__main__":
    main()
