# 🏥 호흡기 질환 AI 분류 시스템

Gemma 3 (4B IT) 모델을 **QLoRA(Quantized Low-Rank Adaptation)** 방식으로 파인튜닝하여 6개 호흡기 질환을 정확히 분류하는 시스템입니다.

본 프로젝트는 **구글의 순수 모델(Vanilla)**과 **개선된 학습 모델(QLoRA)**, 그리고 **의료 특화 모델(MedGemma Baseline)**을 비교하여 파인튜닝의 효용성을 입증합니다.

| 구분 | 모델명 | 역할 |
|------|--------|------|
| **실험군** | `Gemma 3 4B + Medical QLoRA` | 증상 데이터로 직접 학습시킨 고도화 모델 |
| **대조군 1** | `Gemma 3 4B (Vanilla)` | 파인튜닝 되지 않은 순수 일반 모델 |
| **대조군 2** | `MedGemma 4B (Baseline)` | 의료 도메인 사전학습 모델 (No Fine-tuning) |

**GPU 서버 학습 + Mac 추론** 하이브리드 아키텍처를 사용합니다.

## 지원 질환 (6종)

| 질환 | 핵심 증상 |
|------|----------|
| 감기 | 콧물, 코막힘, 인후염, 목 통증, 가벼운 기침 |
| 독감 | 38도 이상 고열, 심한 근육통, 전신 관절통, 오한 |
| 코로나19 | 후각/미각 상실, 마른기침, 호흡곤란 |
| 알레르기 비염 | 발작적 재채기, 맑은 콧물, 코/눈 가려움 |
| 축농증 | 누런 콧물, 안면부 압박감, 후비루 |
| 기관지염 | 발작적 기침, 화농성 가래, 천명음, 흉부 통증 |

## 기술 스택

| 구분 | 기술 |
|------|------|
| **학습 (GPU)** | PyTorch + PEFT + TRL, 4-bit 양자화 (bitsandbytes) |
| **추론 (Mac)** | Apple MLX, 4-bit 양자화 |
| **베이스 모델** | `google/gemma-3-4b-it`, `google/medgemma-4b-it` |
| **파인튜닝** | QLoRA (Quantized Low-Rank Adaptation) |
| **데이터** | 의학 가이드라인 기반 600건 (질환당 100건) |

## 파이프라인 개요

```
┌──────────────────────────────────────────────┐
│                 LOCAL (Mac)                   │
│                                              │
│  [1] generate_dataset.py → 600건 JSONL       │
│  [2] prepare_data.py → train/valid/test      │
│         ↓ 데이터 업로드                       │
└──────────────────────────────────────────────┘
                    ↓
┌──────────────────────────────────────────────┐
│              GPU SERVER (CUDA)                │
│                                              │
│  [3] train_gpu.py → QLoRA 학습               │
│  [4] evaluate.py → 4모델 비교 평가           │
│         ↓ 어댑터 다운로드                     │
└──────────────────────────────────────────────┘
                    ↓
┌──────────────────────────────────────────────┐
│                 LOCAL (Mac)                   │
│                                              │
│  [5] convert_and_fuse.py → MLX 변환          │
│  [6] inference.py → 추론 (토큰 최적화 적용)  │
└──────────────────────────────────────────────┘
```

## 사전 요구사항

### Mac (추론)
- Apple Silicon (M1/M2/M3/M4)
- Python 3.10+
- 16GB+ 통합 메모리 (32GB+ 권장)

### GPU 서버 (학습)
- NVIDIA GPU (16GB+ VRAM)
- CUDA 11.8+
- Python 3.10+

## 실행 가이드

### 1단계: 환경 설정

```bash
# Mac: 가상환경 + 추론 의존성
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# GPU 서버: 학습 의존성
pip install -r requirements_gpu.txt
```

### 2단계: 데이터셋 생성 (Mac 또는 GPU)

```bash
# 호흡기 질환 학습 데이터 600건 생성
python generate_dataset.py

# train/valid/test 분할 (70/15/15)
python prepare_data.py
```

### 3단계: GPU 학습

```bash
# Gemma 3 4B QLoRA 학습 (실험군 생성)
python train_gpu.py --model gemma3

# 설정 변경: train_config.yaml 수정
```

### 4단계: 비교 평가 (GPU)

```bash
# 4모델 비교 평가 (Gemma Base/QLoRA, MedGemma Base/QLoRA)
python evaluate.py

# 토큰 최적화 포함 평가
python evaluate.py --opt-levels 0 1 2

# 특정 모델만 평가
python evaluate.py --models gemma3_base gemma3_qlora

# 결과 확인
cat results/evaluation_report.md
```

### 5단계: Mac에서 추론

```bash
# 1. 모델 다운로드 (Mac에서)
python convert_model.py --model gemma3

# 2. GPU 어댑터 → MLX 변환 (어댑터 파일 필요)
python convert_and_fuse.py

# 3. 추론
python inference.py                    # 대화형 모드
python inference.py --test             # 일괄 테스트
python inference.py --optimize 1       # 토큰 최적화 (중간)
python inference.py --optimize 2       # 토큰 최적화 (공격적)
python inference.py --token-analysis   # 토큰 분석 (모델 불필요)
```

## 토큰 최적화

3단계 최적화로 프롬프트 토큰을 절감합니다:

| Level | 이름 | 절감률 |
|-------|------|--------|
| 0 | Original | 기준 |
| 1 | Moderate | ~30% |
| 2 | Aggressive | ~50% |

```bash
# 토큰 분석만 (모델 로드 없이)
python token_optimizer.py --test

# 최적화 적용 추론
python inference.py --optimize 1
```

## 프로젝트 구조

```
├── requirements.txt              # Mac 추론용 의존성
├── requirements_gpu.txt          # GPU 학습용 의존성
├── generate_dataset.py           # 학습 데이터 생성
├── prepare_data.py               # 데이터 변환 + train/valid/test 분할
├── train_config.yaml             # GPU 학습 설정
├── train_gpu.py                  # PyTorch QLoRA 학습 (GPU)
├── train.py                      # 학습 안내 (GPU 리다이렉트)
├── evaluate.py                   # 4모델 비교 평가 (GPU)
├── token_optimizer.py            # 토큰 최적화 모듈
├── convert_model.py              # MLX 모델 다운로드 (Mac)
├── convert_and_fuse.py           # PyTorch→MLX 변환 (Mac)
├── inference.py                  # 추론 + 토큰 최적화 (Mac)
├── data/
│   ├── train.jsonl               # 학습 세트 (420건)
│   ├── valid.jsonl               # 검증 세트 (90건)
│   └── test.jsonl                # 평가 세트 (90건)
├── adapters/
│   ├── gemma3/                   # Gemma 3 어댑터
│   └── medgemma/                 # MedGemma 어댑터
├── models/
│   ├── gemma-3-4b-it-4bit/       # MLX Gemma 3 모델
│   ├── medgemma-4b-it-4bit/      # MLX MedGemma 모델
│   ├── gemma3-fused/             # 퓨즈된 Gemma 3
│   └── medgemma-fused/           # 퓨즈된 MedGemma
└── results/
    ├── evaluation_results.json   # 평가 원시 데이터
    ├── evaluation_report.md      # 평가 보고서
    └── confusion_matrix.png      # 혼동 행렬 시각화
```

## 평가 지표

| 지표 | 설명 |
|------|------|
| Accuracy | 대표 질환 정확 분류율 |
| Precision / Recall / F1 | 질환별 + macro 평균 |
| JSON 준수율 | 유효 JSON 출력 비율 |
| Avg Latency | 건당 평균 추론 시간 |
| Token Count | 평균 입출력 토큰 수 |

## 성능 조정

### GPU 학습 (`train_config.yaml`)

| 설정 | 기본값 | 메모리 절약 |
|------|--------|------------|
| `per_device_train_batch_size` | 2 | 1로 줄이기 |
| `gradient_accumulation_steps` | 4 | 8로 늘리기 |
| `lora.r` | 8 | 4로 줄이기 |
| `max_seq_length` | 2048 | 1024로 줄이기 |
