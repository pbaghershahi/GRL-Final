#!/bin/bash
set -euo pipefail

cleanup() {
    # GRPOLambda: ensure Ctrl+C or failures tear down local Ray workers in this dedicated training pod.
    ray stop --force || true
}
trap cleanup EXIT INT TERM

# GRPOLambda: matched single-L40 GRPO-Lambda experiment.
MODEL_PATH="${MODEL_PATH:-PKU-ML/G1-CoT-SFT-3B}"
TOKENIZER_PATH="${TOKENIZER_PATH:-Qwen/Qwen2.5-3B-Instruct}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-/pvcdata/grl_experiments/grpo_lambda_recent_pagerank}"
SAVE_DIR="${EXPERIMENT_ROOT}/checkpoints"
ROLLOUT_DIR="${EXPERIMENT_ROOT}/rollouts"
VALIDATION_DIR="${EXPERIMENT_ROOT}/validation"
LOG_DIR="${EXPERIMENT_ROOT}/logs"
export TENSORBOARD_DIR="${EXPERIMENT_ROOT}/tensorboard"
BEST_CHECKPOINT_METRIC="${BEST_CHECKPOINT_METRIC:-null}"

GRAPH_DATA_DIR="${GRAPH_DATA_DIR:-data}"
graph_train_path="${GRAPH_TRAIN_PATH:-${GRAPH_DATA_DIR}/train.parquet}"
graph_test_path="${GRAPH_TEST_PATH:-${GRAPH_DATA_DIR}/test.parquet}"
train_files="['$graph_train_path']"
test_files="['$graph_test_path']"
GRAPH_METRIC_REWARD_WEIGHT="${GRAPH_METRIC_REWARD_WEIGHT:-0.1}"
GRAPH_METRIC_REWARD_METRIC="${GRAPH_METRIC_REWARD_METRIC:-pagerank}"
GRAPH_METRIC_REWARD_PATH="${GRAPH_METRIC_REWARD_PATH:-data/networkx_graphs/train/graph_metrics.json}"
GRAPH_METRIC_REWARD_TRAIN_PATH="${GRAPH_METRIC_REWARD_TRAIN_PATH:-data/networkx_graphs/train/graph_metrics.json}"
GRAPH_METRIC_REWARD_VAL_PATH="${GRAPH_METRIC_REWARD_VAL_PATH:-data/networkx_graphs/val/graph_metrics.json}"

mkdir -p "$SAVE_DIR" "$TENSORBOARD_DIR" "$ROLLOUT_DIR" "$VALIDATION_DIR" "$LOG_DIR"
RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_DIR}/train_${RUN_TIMESTAMP}.log"

if [[ ! -f "$graph_train_path" || ! -f "$graph_test_path" ]]; then
    echo "Missing graph parquet data. Expected $graph_train_path and $graph_test_path." >&2
    exit 1
fi

PYTHON_BIN=/usr/bin/python
"$PYTHON_BIN" -m trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.grpo_lambda.lamda=0.98 \
    algorithm.grpo_lambda.gamma=1.0 \
    algorithm.grpo_lambda.style=recent \
    algorithm.grpo_lambda.update_style=ppo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.prompt_key=prompt \
    data.truncation='error' \
    data.max_training_samples=10000 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    +actor_rollout_ref.model.tokenizer_path="$TOKENIZER_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
    actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.n=3 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=graph \
    reward_model.reward_kwargs.graph_metric_reward_weight="$GRAPH_METRIC_REWARD_WEIGHT" \
    reward_model.reward_kwargs.graph_metric_reward_metric="$GRAPH_METRIC_REWARD_METRIC" \
    reward_model.reward_kwargs.graph_metric_reward_path="$GRAPH_METRIC_REWARD_PATH" \
    reward_model.reward_kwargs.graph_metric_reward_train_path="$GRAPH_METRIC_REWARD_TRAIN_PATH" \
    reward_model.reward_kwargs.graph_metric_reward_val_path="$GRAPH_METRIC_REWARD_VAL_PATH" \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    trainer.project_name='G1_3B_GRPO_vs_GRPO_Lambda' \
    trainer.experiment_name='grpo_lambda_recent_pagerank' \
    trainer.rollout_data_dir="$ROLLOUT_DIR" \
    trainer.validation_data_dir="$VALIDATION_DIR" \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.best_checkpoint.enabled=True \
    trainer.best_checkpoint.metric="$BEST_CHECKPOINT_METRIC" \
    trainer.best_checkpoint.mode=max \
    trainer.best_checkpoint.min_delta=0.0 \
    trainer.val_before_train=True \
    trainer.test_freq=-1 \
    trainer.n_gpus_per_node=1 \
    trainer.default_local_dir="$SAVE_DIR" \
    trainer.total_epochs=1 \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    +critic.model.fsdp_config.model_dtype=bf16 \
    2>&1 | tee "$LOG_FILE"
