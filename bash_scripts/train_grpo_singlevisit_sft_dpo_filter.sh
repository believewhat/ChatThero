    export CUDA_VISIBLE_DEVICES=0,1
    # export VLLM_USE_V1=0
    # export TORCH_COMPILE_BACKEND="eager"
    # export TORCH_INDUCTOR_FORCE_DISABLE_CACHES=1
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export RAY_OVERRIDE_ENV_VARS=CUDA_VISIBLE_DEVICES
    export DATA_DIR='/home/talha/talha/persuasion/persuasion_rl_single_turn/verl/data/persuasion_rl_single_turn/medium'
    export PYTHONPATH=/home/talha/talha/persuasion/persuasion_rl_single_turn/verl:$PYTHONPATH
    export HYDRA_FULL_ERROR=1
    export RAY_DEDUP_LOGS=0
    export RAY_TMPDIR=$HOME/ray
    # Increase timeout for the worker registration (default is often too short for large models)
    export RAY_ray_wait_register_center_timeout=300

    # Increase the GCS (Global Control Store) timeout
    export RAY_gcs_rpc_server_reconnect_timeout_s=300

    # Tell vLLM to wait longer for the model to initialize/respond
    export VLLM_ENGINE_ITERATION_TIMEOUT_S=300

    rm -rf "/tmp/ray/session_latest" 2>/dev/null

    WAND_PROJECT='persuasion_rl'

    # export BASE_MODEL='meta-llama/Llama-3.2-3B'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-llama3.2-3b-em
    # export BASE_MODEL='meta-llama/Llama-3.2-3B-Instruct'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-llama3.2-3b-it-em
    # export BASE_MODEL='meta-llama/Llama-3.1-8B'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-llama3.1-8b-em
    # export BASE_MODEL='meta-llama/Llama-3.1-8B-Instruct'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-llama3.1-8b-it-em

    # export BASE_MODEL='/home/talha/talha/persuasion/results/persuasion_training/qwen2_5_3b/trained_nurse_model_mix_difficulty/chatbot0/checkpoint-720' 
    # export BASE_MODEL='meta-llama/Llama-3.2-1B-Instruct'
    # export BASE_MODEL='/home/talha/talha/persuasion/results/persuasion_training/qwen3_1_7b/sft_nurse/chatbot0/checkpoint-1000'

    export BASE_MODEL='Qwen/Qwen3-1.7B'
    export LORA_ADAPTER='/home/talha/talha/persuasion/results/persuasion_training/qwen3_1_7b/dpo_from_sft_nurse_filter_data/qwen3_1_7b_dpo_nurse_sft_base_run_filter_data_1/chatbot0/checkpoint-600'
    export EXPERIMENT_NAME=multi_turn_grpo_qwen3_1_7b_sft_dpo_filler_MEDIUM_exp9_async
    export RUN_ID=multi_turn_grpo_qwen3_1_7b_sft_dpo_filler_MEDIUM_exp9_async
    # export BASE_MODEL='Qwen/Qwen2.5-3B-Instruct'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-3b-it-em
    # export BASE_MODEL='Qwen/Qwen2.5-7B'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-7b-em
    # export BASE_MODEL='Qwen/Qwen2.5-7B-Instruct'
    # export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-7b-it-em

    # set -x
    export VLLM_ATTENTION_BACKEND=FLASH_ATTN # vllm + qwen2-7b with flash_attn has some issues

    # max_prompt_length = (config['training']['max_start_length'] + config['training']['max_response_length'] * (config['training']['max_turns'] - 1) + config['training']['max_obs_length'] * config['training']['max_turns'])

    use_dynamic_bsz=False

    PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0,1,2 python3 -m verl.trainer.main_ppo \
        data.train_files=$DATA_DIR/train_medium.parquet \
        data.val_files=$DATA_DIR/small_test_medium.parquet \
        hydra/job_logging=disabled \
        hydra/hydra_logging=disabled \
        hydra.run.dir=. \
        hydra.output_subdir=null \
        +patient_model=gpt-5-mini \
        data.train_batch_size=16 \
        data.val_batch_size=4 \
        data.prompt_key=nurse_conversation_prompt \
        +data.apply_chat_template_kwargs.enable_thinking=False \
        data.max_prompt_length=6000 \
        data.max_response_length=6000 \
        +data.max_start_length=400 \
        +data.max_obs_length=500 \
        +data.shuffle_train_dataloader=True \
        algorithm.adv_estimator=grpo \
        actor_rollout_ref.model.path=$BASE_MODEL \
        actor_rollout_ref.model.lora_rank=64 \
        actor_rollout_ref.model.lora_alpha=64 \
        actor_rollout_ref.model.enable_gradient_checkpointing=true \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.optim.lr=5e-6 \
        actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.2 \
        actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
        actor_rollout_ref.actor.use_kl_loss=true \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.ppo_mini_batch_size=16 \
        actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
        actor_rollout_ref.actor.fsdp_config.param_offload=true \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.model.lora_adapter_path=$LORA_ADAPTER \
        actor_rollout_ref.rollout.load_format=safetensors \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
        +actor_rollout_ref.ref.model.path=$BASE_MODEL \
        +actor_rollout_ref.ref.model.lora_rank=64 \
        +actor_rollout_ref.ref.model.lora_alpha=64 \
        +actor_rollout_ref.ref.model.lora_adapter_path=$LORA_ADAPTER \
        +actor_rollout_ref.ref.model.enable_gradient_checkpointing=false \
        actor_rollout_ref.ref.fsdp_config.param_offload=true \
        actor_rollout_ref.actor.kl_loss_coef=0.01 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.rollout.n=4 \
        actor_rollout_ref.rollout.temperature=1 \
        trainer.logger=wandb \
        trainer.val_only=false \
        trainer.val_before_train=false \
        +do_conversations=true \
        trainer.default_hdfs_dir=null \
        trainer.n_gpus_per_node=2 \
        trainer.nnodes=1 \
        trainer.save_freq=10 \
        trainer.max_actor_ckpt_to_keep=5 \
        trainer.test_freq=50 \
        trainer.balance_batch=False \
        trainer.resume_mode=resume_from_path \
        trainer.resume_from_path=/home/talha/talha/persuasion/persuasion_rl_single_turn/verl_checkpoints/$EXPERIMENT_NAME/ \
        trainer.project_name=$WAND_PROJECT \
        trainer.experiment_name=$EXPERIMENT_NAME \
        algorithm.use_kl_in_reward=false \
        trainer.total_training_steps=200 \
        trainer.default_hdfs_dir=null \
        actor_rollout_ref.rollout.mode=sync \
        actor_rollout_ref.actor.fsdp_config.use_orig_params=true \
        trainer.default_local_dir=/home/talha/talha/persuasion/persuasion_rl_single_turn/verl_checkpoints/$EXPERIMENT_NAME | tee $EXPERIMENT_NAME.log

    # actor_rollout_ref.actor.fsdp_config.grad_offload=true \
    # actor_rollout_ref.rollout.n_agent=4 \
    # actor_rollout_ref.actor.state_masking=true \

    #  \