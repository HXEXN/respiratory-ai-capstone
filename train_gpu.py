"""
Gemma 3 / MedGemma QLoRA 파인튜닝 스크립트 (GPU 서버용)
- PyTorch + PEFT + TRL 기반
- 4-bit 양자화 (bitsandbytes) + LoRA 어댑터 학습
- Gemma 3 4B 또는 MedGemma 4B 선택 가능
"""

import argparse
import json
import os
import sys

import yaml
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig


def load_config(config_path: str = "train_config.yaml") -> dict:
    """학습 설정 로드"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset_jsonl(path: str) -> Dataset:
    """JSONL 파일을 HuggingFace Dataset으로 로드"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return Dataset.from_list(data)


def format_chat(example: dict, tokenizer) -> dict:
    """
    messages 형식을 토크나이저의 chat template으로 변환
    데이터에는 이미 messages 형식이 포함되어 있음
    """
    messages = example["messages"]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def setup_model_and_tokenizer(model_id: str, config: dict):
    """모델과 토크나이저 로드 (4-bit 양자화)"""
    quant_cfg = config["quantization"]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
    )

    print(f"🔄 모델 로드 중: {model_id}")
    print(f"   양자화: 4-bit NF4, compute dtype: {quant_cfg['bnb_4bit_compute_dtype']}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    print(f"✅ 모델 로드 완료!")
    return model, tokenizer


def setup_lora(model, config: dict):
    """LoRA 어댑터 설정"""
    lora_cfg = config["lora"]

    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        bias=lora_cfg["bias"],
        task_type="CAUSAL_LM",
        target_modules=lora_cfg["target_modules"],
    )

    model = get_peft_model(model, peft_config)

    trainable, total = model.get_nb_trainable_parameters()
    print(f"📊 학습 파라미터: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

    return model, peft_config


def train(
    model_name: str = "gemma3",
    config_path: str = "train_config.yaml",
    hf_token: str = None,
):
    """
    QLoRA 학습 실행

    Args:
        model_name: "gemma3" 또는 "medgemma"
        config_path: 설정 파일 경로
        hf_token: HuggingFace 접근 토큰
    """
    # 설정 로드
    config = load_config(config_path)
    train_cfg = config["training"]

    # 모델 ID 결정
    if model_name == "gemma3":
        model_id = config["models"]["gemma3"]["id"]
        adapter_output = config["output"]["gemma3_adapter"]
        display_name = config["models"]["gemma3"]["name"]
    else:
        print(f"❌ 지원하지 않는 모델: {model_name}")
        print("   이 프로젝트 아키텍처에서 MedGemma는 파인튜닝되지 않는 순수 Baseline입니다.")
        sys.exit(1)

    # HuggingFace 토큰 설정
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    print("=" * 60)
    print(f"🚀 {display_name} QLoRA 파인튜닝 시작")
    print("=" * 60)

    # 데이터 로드
    data_dir = config["data_dir"]
    train_path = os.path.join(data_dir, "train.jsonl")
    valid_path = os.path.join(data_dir, "valid.jsonl")

    if not os.path.exists(train_path):
        print(f"❌ 학습 데이터를 찾을 수 없습니다: {train_path}")
        print("   먼저 다음 명령을 실행하세요:")
        print("   python generate_dataset.py")
        print("   python prepare_data.py")
        sys.exit(1)

    train_dataset = load_dataset_jsonl(train_path)
    eval_dataset = load_dataset_jsonl(valid_path)

    print(f"📂 학습 데이터: {len(train_dataset)}건")
    print(f"📂 검증 데이터: {len(eval_dataset)}건")

    # 모델 & 토크나이저
    model, tokenizer = setup_model_and_tokenizer(model_id, config)

    # 데이터 포맷팅
    train_dataset = train_dataset.map(
        lambda x: format_chat(x, tokenizer), remove_columns=train_dataset.column_names
    )
    eval_dataset = eval_dataset.map(
        lambda x: format_chat(x, tokenizer), remove_columns=eval_dataset.column_names
    )

    # LoRA 설정
    model, peft_config = setup_lora(model, config)

    # 출력 디렉토리
    os.makedirs(adapter_output, exist_ok=True)

    # 학습 설정
    sft_config = SFTConfig(
        output_dir=adapter_output,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        max_seq_length=train_cfg["max_seq_length"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        eval_steps=train_cfg["eval_steps"],
        eval_strategy="steps",
        fp16=train_cfg["fp16"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        optim=train_cfg["optim"],
        seed=config["seed"],
        report_to="none",
        dataset_text_field="text",
    )

    # 트레이너 초기화
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
    )

    # 학습 실행
    print(f"\n🏋️ 학습 시작...")
    print(f"   Epochs: {train_cfg['num_train_epochs']}")
    print(f"   Batch size: {train_cfg['per_device_train_batch_size']}")
    print(f"   Gradient accumulation: {train_cfg['gradient_accumulation_steps']}")
    print(f"   Learning rate: {train_cfg['learning_rate']}")
    print()

    trainer.train()

    # 어댑터 저장
    trainer.save_model(adapter_output)
    tokenizer.save_pretrained(adapter_output)

    print()
    print("=" * 60)
    print(f"✅ {display_name} 파인튜닝 완료!")
    print(f"   어댑터 저장 위치: {adapter_output}/")
    print()
    print("   다음 단계:")
    print("   python evaluate.py              # 비교 평가")
    print("   python convert_and_fuse.py      # MLX 변환 (Mac)")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA 파인튜닝 (GPU)")
    parser.add_argument(
        "--model",
        type=str,
        default="gemma3",
        choices=["gemma3"],
        help="학습할 모델 (gemma3 전용)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="train_config.yaml",
        help="학습 설정 파일 경로",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="HuggingFace 접근 토큰",
    )

    args = parser.parse_args()
    train(model_name=args.model, config_path=args.config, hf_token=args.hf_token)
