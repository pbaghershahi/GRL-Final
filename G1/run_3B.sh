#!/bin/bash
export TENSORBOARD_DIR="visual/G1_3B"

# GRPOLambda: run a minimal one-epoch smoke test first so the integrated trainer can initialize on a single GPU.
SAVE_DIR="models/G1_3B"
graph_train_path="data/train.parquet"
graph_test_path="data/test.parquet"

train_files="['$graph_train_path']"
test_files="['$graph_test_path']"

PYTHON_BIN=/usr/bin/python
"$PYTHON_BIN" -m trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.grpo_lambda.lamda=0.98 \
    algorithm.grpo_lambda.gamma=1.0 \
    algorithm.grpo_lambda.style=both \
    algorithm.grpo_lambda.update_style=ppo \
    data.train_files="['data/train.parquet']" \
    data.val_files="['data/test.parquet']" \
    data.train_batch_size=2 \
    data.max_prompt_length=256 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.prompt_key=prompt \
    data.truncation='error' \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-3B-Instruct \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=graph \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name='G1_3B' \
    trainer.experiment_name='G1_3B_grp_lambda' \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.val_before_train=False \
    trainer.test_freq=25 \
    trainer.n_gpus_per_node=1 \
    trainer.default_local_dir='models/G1_3B_grpo_lambda' \
    trainer.total_epochs=2 \
    data.max_training_samples=8 \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    +critic.model.fsdp_config.model_dtype=bf16
