"""
모델 다운로드 스크립트 (Mac 추론용)
- Gemma 3 또는 MedGemma 양자화 모델 다운로드
- mlx-community에서 이미 MLX 변환 + 4-bit 양자화 완료된 모델 사용
"""

import argparse
import os
import sys


def download_model(
    model_id: str,
    output_dir: str,
    hf_token: str = None,
):
    """
    mlx-community에서 양자화된 모델 다운로드

    Args:
        model_id: HuggingFace 모델 ID
        output_dir: 다운로드 경로
        hf_token: HuggingFace 접근 토큰
    """
    # hf-xet 비활성화 (호환성)
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    from huggingface_hub import snapshot_download

    print(f"🔄 모델 다운로드 시작...")
    print(f"   모델: {model_id}")
    print(f"   저장 경로: {output_dir}")
    print()

    try:
        path = snapshot_download(
            model_id,
            local_dir=output_dir,
            token=hf_token,
        )
        print(f"\n✅ 모델 다운로드 완료: {path}")

        # 다운로드된 파일 목록 확인
        files = os.listdir(output_dir)
        print(f"   파일 수: {len(files)}")
        total_size = 0
        for f in sorted(files):
            fpath = os.path.join(output_dir, f)
            if os.path.isfile(fpath):
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                total_size += size_mb
                print(f"   📄 {f} ({size_mb:.1f} MB)")
        print(f"   총 크기: {total_size:.1f} MB")

    except Exception as e:
        print(f"\n❌ 다운로드 실패: {e}")
        sys.exit(1)


MODELS = {
    "gemma3": {
        "id": "mlx-community/gemma-3-4b-it-qat-4bit",
        "output": "models/gemma-3-4b-it-4bit",
        "name": "Gemma 3 4B IT (4-bit, MLX)",
    },
    "medgemma": {
        "id": "mlx-community/medgemma-4b-it-4bit",
        "output": "models/medgemma-4b-it-4bit",
        "name": "MedGemma 4B IT (4-bit, MLX)",
    },
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MLX 모델 다운로드")
    parser.add_argument(
        "--model",
        type=str,
        default="gemma3",
        choices=["gemma3", "medgemma", "both"],
        help="다운로드할 모델 (gemma3, medgemma, both)",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace 접근 토큰",
    )

    args = parser.parse_args()

    targets = ["gemma3", "medgemma"] if args.model == "both" else [args.model]

    for target in targets:
        cfg = MODELS[target]
        print()
        print("=" * 60)
        print(f"📦 {cfg['name']} 다운로드")
        print("=" * 60)
        download_model(cfg["id"], cfg["output"], args.hf_token)

    print()
    print("=" * 60)
    print("✅ 모든 모델 다운로드 완료!")
    print()
    print("   추론 실행: python inference.py")
    print("=" * 60)
