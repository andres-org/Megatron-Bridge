#!/bin/bash

#SBATCH --nodes=1
#SBATCH --account=a139
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=1
#SBATCH --time=10:00:00
#SBATCH --job-name=megatron_lm_eval
#SBATCH --output=eval_logs/megatron_evals-%j.out
#SBATCH --error=eval_logs/megatron_evals-%j.err
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH --dependency=singleton
#SBATCH --reservation=PA-2338-RL

# export PYTHONUNBUFFERED=1

# NOTE: the eval logs will be created in the directory where the user is calling this file (eval.sh) from


# Evaluate a Megatron-Bridge checkpoint using lm-evaluation-harness.
# Model config, tokenizer, and parallelism are read from the checkpoint's run_config.yaml.
# EP/TP can be overridden via --ep / --tp to use a different parallelism than training.

# we use ngc 25.06 container

export HF_DATASETS_TRUST_REMOTE_CODE=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --model_dir)
            MODEL_DIR="$2"
            shift 2
            ;;
        --tasks)
            TASKS="$2"
            shift 2
            ;;
        --results_path)
            JSON_RESULTS_PATH="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --nproc_per_node)
            NPROC_PER_NODE="$2"
            shift 2
            ;;
        --ep)
            EXPERT_PARALLEL_SIZE="$2"
            shift 2
            ;;
        --tp)
            TENSOR_PARALLEL_SIZE="$2"
            shift 2
            ;;
        *)
            echo "Unknown parameter passed: $1"
            exit 1
            ;;
    esac
done

export HF_DATASETS_CACHE=$SCRATCH/hf_cache_2 # one can have dataset cache mismatch version for hf datasets

export MEGATRON_LM_PATH=${MEGATRON_LM_PATH:-/users/anowak/open_source/Megatron-LM}
export MEGATRON_BRIDGE_PATH=${MEGATRON_BRIDGE_PATH:-/users/anowak/open_source/Megatron-Bridge}
export ENVIRONMENT_TOML=${ENVIRONMENT_TOML:-ngc_25-11-nemo-alps1} # tested with ngc 25.06 nvidia container

export MODEL_CHECKPOINT_DIR=${MODEL_DIR:-/capstor/store/cscs/swissai/a139/andres_checkpoints/megatron_checkpoints/Qwen3-7B-A1B}
export TASKS=${TASKS:-winogrande}
export JSON_RESULTS_PATH=${JSON_RESULTS_PATH:-$SLURM_SUBMIT_DIR/eval_results.json}
export BATCH_SIZE=${BATCH_SIZE:-32}
export NPROC_PER_NODE=${NPROC_PER_NODE:-1}
export EXPERT_PARALLEL_SIZE=${EXPERT_PARALLEL_SIZE:-1}
export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}


FULL_PATH=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}') # get lm_eval script path

# 2. Get the directory from that path
SCRIPT_DIR=$(dirname "$FULL_PATH")

export SCRIPT_DIR
echo "Submission Dir: $SLURM_SUBMIT_DIR"
echo "Original Script Dir: $SCRIPT_DIR"
echo "Checkpoint: $MODEL_CHECKPOINT_DIR"
echo "EP=${EXPERT_PARALLEL_SIZE} TP=${TENSOR_PARALLEL_SIZE} nproc=${NPROC_PER_NODE}"

# '' everything is treated as a literal string (so no variable expansion until after srun is called), vs "" it is expanded instead
srun --export=ALL --mpi=pmix -l --environment=${ENVIRONMENT_TOML} -u bash -lc "
echo 'Installing lm-eval 0.4.9.2'
source /opt/venv/bin/activate
uv pip install lm-eval==0.4.9.2 math_verify --no-build-isolation --no-deps

echo 'Running eval'

export PYTHONPATH=$MEGATRON_LM_PATH:$MEGATRON_BRIDGE_PATH/src:$MEGATRON_BRIDGE_PATH/scripts/lm_eval:$PYTHONPATH

python -m torch.distributed.run --nproc_per_node=${NPROC_PER_NODE} $SCRIPT_DIR/eval.py \
    --load ${MODEL_CHECKPOINT_DIR} \
    --tasks ${TASKS} \
    --batch-size ${BATCH_SIZE} \
    --output-path ${JSON_RESULTS_PATH} \
    model.expert_model_parallel_size=${EXPERT_PARALLEL_SIZE} \
    model.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE}
"

# Everything else (tokenizer, model config, etc.) is loaded from the checkpoint's run_config.yaml automatically!