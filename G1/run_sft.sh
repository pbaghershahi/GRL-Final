#!/bin/bash

export TENSORBOARD_DIR="train_sft_result/graph-cot-sft-3B"
save_path=models/CoT-SFT-3B

torchrun --standalone --nnodes=1 --nproc_per_node=1 \
     -m trainer.fsdp_sft_trainer \
    data.train_files=/root/G1/datasets/graph_cot_sft/train.parquet \
    data.val_files=/root/G1/datasets/graph_cot_sft/test.parquet \
    data.prompt_key=prompt \
    data.response_key=answer \
    data.prompt_dict_keys=["content"] \
    data.response_dict_keys=["content"] \
    data.train_batch_size=4 \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=3072 \
    data.truncation=left \
    model.partial_pretrain=Qwen/Qwen2.5-3B-Instruct \
    +model.gradient_checkpointing=True \
    trainer.default_local_dir=$save_path \
    trainer.project_name=graph-cot-sft-3B \
    trainer.experiment_name=graph-cot-sft-3B \
    trainer.total_epochs=2 \
    trainer.logger=['console','tensorboard'] \
    trainer.default_hdfs_dir=null
