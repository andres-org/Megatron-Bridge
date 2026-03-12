#!/bin/bash

#SBATCH --nodes=1
#SBATCH --account=a139
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=1
#SBATCH --time=10:00:00
#SBATCH --job-name=megatron_bridge_lm_eval
#SBATCH --output=eval_logs/megatron_bridge_lm_evals-%j.out
#SBATCH --error=eval_logs/megatron_bridge_lm_evals-%j.err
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
        --start_iter)
            START_ITER="$2"
            shift 2
            ;;
        --seq_len)
            SEQ_LEN="$2"
            shift 2
            ;;
        --gbs)
            GBS="$2"
            shift 2
            ;;
        --wandb_project)
            WANDB_PROJECT="$2"
            shift 2
            ;;
        --wandb_run_name)
            WANDB_RUN_NAME="$2"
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
export BATCH_SIZE=${BATCH_SIZE:-32}
export NPROC_PER_NODE=${NPROC_PER_NODE:-1}
export EXPERT_PARALLEL_SIZE=${EXPERT_PARALLEL_SIZE:-1}
export TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
export START_ITER=${START_ITER:-0}
export SEQ_LEN=${SEQ_LEN:-}
export GBS=${GBS:-}
export WANDB_PROJECT=${WANDB_PROJECT:-}
export WANDB_RUN_NAME=${WANDB_RUN_NAME:-}


FULL_PATH=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/Command=/{print $2}') # get lm_eval script path

# 2. Get the directory from that path
SCRIPT_DIR=$(dirname "$FULL_PATH")

export SCRIPT_DIR
echo "Submission Dir: $SLURM_SUBMIT_DIR"
echo "Original Script Dir: $SCRIPT_DIR"
echo "Checkpoint base dir: $MODEL_CHECKPOINT_DIR"
echo "EP=${EXPERT_PARALLEL_SIZE} TP=${TENSOR_PARALLEL_SIZE} nproc=${NPROC_PER_NODE}"
echo "START_ITER=${START_ITER} SEQ_LEN=${SEQ_LEN} GBS=${GBS}"

# Results are saved under eval_results/<wandb_entity>/<model_name>/<date>/iter_<N>.json
MODEL_NAME=$(basename "$MODEL_CHECKPOINT_DIR")
WANDB_ENTITY=${WANDB_ENTITY:-unknown_entity}
RUN_DATE=$(date +%Y-%m-%d)
RESULTS_BASE_DIR=${SLURM_SUBMIT_DIR}/eval_results/${WANDB_ENTITY}/${MODEL_NAME}/${RUN_DATE}
mkdir -p "$RESULTS_BASE_DIR"

# Collect and sort all iter_* checkpoint folders >= START_ITER
ITER_DIRS=()
for iter_dir in $(ls -d ${MODEL_CHECKPOINT_DIR}/iter_* 2>/dev/null | sort); do
    iter_num=$(basename "$iter_dir" | sed 's/iter_0*//')
    iter_num=${iter_num:-0}
    if [[ "$iter_num" -ge "$START_ITER" ]]; then
        ITER_DIRS+=("$iter_dir")
    fi
done

if [[ ${#ITER_DIRS[@]} -eq 0 ]]; then
    echo "No iter_* checkpoints found in ${MODEL_CHECKPOINT_DIR} with iter >= ${START_ITER}"
    exit 1
fi

echo "Found ${#ITER_DIRS[@]} checkpoint(s) to evaluate: ${ITER_DIRS[*]}"

# '' everything is treated as a literal string (so no variable expansion until after srun is called), vs "" it is expanded instead
for CKPT_DIR in "${ITER_DIRS[@]}"; do
    ITER_NUM=$(basename "$CKPT_DIR" | sed 's/iter_0*//')
    ITER_NUM=${ITER_NUM:-0}

    # Compute tokens consumed at this iteration (0 if seq_len/gbs not provided)
    if [[ -n "$SEQ_LEN" && -n "$GBS" ]]; then
        TOKENS_CONSUMED=$(( ITER_NUM * SEQ_LEN * GBS ))
    else
        TOKENS_CONSUMED=0
    fi

    ITER_RESULTS_PATH="${RESULTS_BASE_DIR}/iter_${ITER_NUM}.json"

    echo ""
    echo "=== Evaluating iter ${ITER_NUM} | tokens_consumed=${TOKENS_CONSUMED} | checkpoint: ${CKPT_DIR} ==="

    # Build optional wandb args
    WANDB_ARGS=""
    [[ -n "$WANDB_PROJECT" ]] && WANDB_ARGS="$WANDB_ARGS --wandb-project ${WANDB_PROJECT}"
    [[ -n "$WANDB_RUN_NAME" ]] && WANDB_ARGS="$WANDB_ARGS --wandb-run-name ${WANDB_RUN_NAME}"
    [[ "$TOKENS_CONSUMED" -gt 0 ]] && WANDB_ARGS="$WANDB_ARGS --tokens-consumed ${TOKENS_CONSUMED}"

    srun --export=ALL --mpi=pmix -l --environment=${ENVIRONMENT_TOML} -u bash -lc "
source /opt/venv/bin/activate
echo 'Installing lm-eval 0.4.9.2'
uv pip install lm-eval==0.4.9.2 math_verify wandb --no-build-isolation --no-deps

export PYTHONPATH=$MEGATRON_LM_PATH:$MEGATRON_BRIDGE_PATH/src:$MEGATRON_BRIDGE_PATH/scripts/lm_eval:$PYTHONPATH

echo 'Running eval for iter ${ITER_NUM}'
python -m torch.distributed.run --nproc_per_node=${NPROC_PER_NODE} $SCRIPT_DIR/eval.py \
    --load ${MODEL_CHECKPOINT_DIR} \
    --iteration ${ITER_NUM} \
    --tasks ${TASKS} \
    --batch-size ${BATCH_SIZE} \
    --output-path ${ITER_RESULTS_PATH} \
    ${WANDB_ARGS} \
    model.expert_model_parallel_size=${EXPERT_PARALLEL_SIZE} \
    model.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE}
"
done

# Everything else (tokenizer, model config, etc.) is loaded from the checkpoint's run_config.yaml automatically!