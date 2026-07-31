#!/bin/bash

set -e
set -x

export TENSORBOARD_DIR=/root/tf-logs
export FLASHINFER_DISABLE_VERSION_CHECK=1
# 替换原来的 VLLM_USE_FLASHINFER=0
export VLLM_USE_FLASHINFER_SAMPLER=0

EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen2.5_vl_prideMM_grpo_$(date +%Y%m%d_%H%M%S)}
MODEL_PATH=${MODEL_PATH:-models/Qwen2.5-VL-7B-SFT-Merged}
TRAIN_FILE=${TRAIN_FILE:-data/prideMM/train_rl_updated.json}
VAL_FILE=${VAL_FILE:-data/prideMM/val_rl.json}

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.image_dir=/root/autodl-tmp/EasyR1/images/prideMM \
    data.prompt_key=prompt \
    data.answer_key=answer \
    data.image_key=images \
    data.format_prompt=examples/format_prompt/meme.jinja \
    data.max_prompt_length=2048 \
    data.max_response_length=2048 \
    data.rollout_batch_size=32 \
    data.val_batch_size=64 \
    data.seed=42 \
    data.filter_overlong_prompts=false \
    algorithm.kl_coef=1e-2 \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.trust_remote_code=true \
    worker.actor.model.freeze_vision_tower=true \
    worker.actor.model.lora.rank=64 \
    worker.actor.model.lora.alpha=128 \
    worker.actor.global_batch_size=32 \
    worker.actor.micro_batch_size_per_device_for_update=8 \
    worker.actor.micro_batch_size_per_device_for_experience=8 \
    worker.actor.max_grad_norm=1.0 \
    worker.actor.optim.lr=5e-6 \
    worker.actor.optim.weight_decay=1.0e-2 \
    worker.actor.optim.lr_warmup_ratio=0.05 \
    worker.actor.fsdp.torch_dtype=bf16 \
    worker.rollout.n=6 \
    worker.rollout.temperature=0.9 \
    worker.rollout.top_p=0.95 \
    worker.rollout.limit_images=1 \
    worker.rollout.max_model_len=8192 \
    worker.rollout.gpu_memory_utilization=0.6 \
    worker.rollout.tensor_parallel_size=1 \
    worker.reward.reward_function=examples/reward_function/meme.py:compute_score \
    trainer.total_epochs=5 \
    trainer.project_name=prideMM_rl \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.logger='["console","tensorboard"]' \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.val_freq=10 \
    trainer.val_generations_to_log=5 \
    trainer.save_freq=64 \
    trainer.save_limit=5 \
    trainer.max_steps=320