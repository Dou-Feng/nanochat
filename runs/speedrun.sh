#!/bin/bash

# This script is configured to train your own GPT-2 grade LLM (pretraining + finetuning)
# It is designed to run on a blank 8XH100 GPU node and takes approximately 1.5 hours to complete.

# 1) Example launch (simplest):
# bash runs/speedrun.sh
# 2) Example launch in a screen session (because the run takes ~1.5 hours):
# screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh
# 3) Example launch with wandb logging, but see below for setting up wandb first:
# WANDB_RUN=speedrun screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh

# Default intermediate artifacts directory is in ~/.cache/nanochat
# stop at the first failing step instead of cascading into confusing errors
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# -----------------------------------------------------------------------------
# Python venv setup with uv

# install uv (if not already installed)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# create a .venv local virtual environment (if it doesn't exist)
[ -d ".venv" ] || uv venv
# install the repo dependencies
uv sync --extra gpu
# activate venv so that `python` uses the project's venv instead of system python
source .venv/bin/activate

# -----------------------------------------------------------------------------
# wandb setup
# If you wish to use wandb for logging (it's nice!, recommended).
# 1) Make sure to first log in to wandb, e.g. run:
#    `wandb login`
# 2) Set the WANDB_RUN environment variable when running this script, e.g.:
#    `WANDB_RUN=d26 bash speedrun.sh`
if [ -z "$WANDB_RUN" ]; then
    # by default use "dummy" : it's handled as a special case, skips logging to wandb
    WANDB_RUN=dummy
fi

# -----------------------------------------------------------------------------
# Tokenizer

# Download the first ~2B characters of pretraining dataset
# each data shard is ~250M chars
# so we download 2e9 / 250e6 = 8 data shards at this point
# each shard is ~100MB of text (compressed), so this is about ~800MB of data on disk
# look at dev/repackage_data_reference.py for details on how this data was prepared
python -m nanochat.dataset -n 8
# Immediately also kick off downloading more shards in the background while tokenizer trains
# Approximately 150 shards are needed for GPT-2 capability pretraining, add 20 for padding.
# The maximum total number of shards available in the entire dataset is 6542.
python -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!
# train the tokenizer with vocab size 2**15 = 32768 on ~2B characters of data
if [ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ]; then
    echo "[tokenizer] tokenizer.pkl already exists, skipping tok_train/tok_eval"
else
    python -m scripts.tok_train
    # evaluate the tokenizer (report compression ratio etc.)
    python -m scripts.tok_eval
fi

# -----------------------------------------------------------------------------
# Base model (pretraining)
# The downloader prints a "[dataset] x/171 shards ... MB/s ... ETA" line every
# 10s; this loop is a heartbeat in case its output is buffered or it stalls.
echo "Waiting for dataset download to complete..."
while kill -0 "$DATASET_DOWNLOAD_PID" 2>/dev/null; do
    N_SHARDS=$(ls "$NANOCHAT_BASE_DIR/base_data_climbmix"/*.parquet 2>/dev/null | wc -l)
    N_GB=$(du -sb "$NANOCHAT_BASE_DIR/base_data_climbmix" 2>/dev/null | awk '{printf "%.1f", $1/1e9}')
    echo "[data] $(date '+%H:%M:%S') ${N_SHARDS:-0} shards ready, ${N_GB:-0} GB on disk, downloader alive"
    sleep 30
done
wait $DATASET_DOWNLOAD_PID
echo "[data] dataset download finished"

# Single-GPU (RTX 3080, 10 GB) configuration.
# Differences vs the 8xH100 recipe:
#   * --nproc_per_node=1 (one card)
#   * no --fp8            (FP8 needs Ada/Hopper; the 3080 is SM 8.6)
#   * --depth=12          (d24 is 1.4B params and does not fit in 10 GB)
#   * --window-pattern L  (SDPA has no sliding-window support, so SSSL is slower)
#   * cheaper evals       (default --eval-tokens would evaluate 42M tokens each time)
# base_train only resumes when asked explicitly, so look for the latest checkpoint
# and pass --resume-from-step (otherwise a re-run of speedrun.sh starts at step 0).
BASE_CKPT_DIR="$NANOCHAT_BASE_DIR/base_checkpoints/d12"
RESUME_ARGS=()
shopt -s nullglob
BASE_MODELS=("$BASE_CKPT_DIR"/model_*.pt)
shopt -u nullglob
if [ ${#BASE_MODELS[@]} -gt 0 ]; then
    LAST_MODEL=$(printf '%s\n' "${BASE_MODELS[@]}" | sort | tail -n 1)
    LAST_STEP=$(basename "$LAST_MODEL" .pt)
    LAST_STEP=${LAST_STEP#model_}
    LAST_STEP=$((10#$LAST_STEP)) # strip leading zeros so bash doesn't treat it as octal
    echo "[train] found base checkpoint at step $LAST_STEP, resuming from there"
    RESUME_ARGS=(--resume-from-step="$LAST_STEP")
fi
torchrun --standalone --nproc_per_node=1 -m scripts.base_train -- \
    --depth=12 --window-pattern L --max-seq-len=1024 --device-batch-size=8 \
    --target-param-data-ratio=8 \
    --eval-every=500 --eval-tokens=2097152 --core-metric-every=-1 --sample-every=-1 \
    --run=$WANDB_RUN "${RESUME_ARGS[@]}"
# evaluate the model: CORE metric, BPB on train/val, and draw samples
EVAL_CSV="$NANOCHAT_BASE_DIR/base_eval/base_model_$(printf '%06d' "${LAST_STEP:-0}").csv"
if [ -n "${LAST_STEP:-}" ] && [ -f "$EVAL_CSV" ]; then
    echo "[eval] found base_eval results at $EVAL_CSV, skipping base_eval"
else
    torchrun --standalone --nproc_per_node=1 -m scripts.base_eval -- --device-batch-size=8
fi

# -----------------------------------------------------------------------------
# SFT (teach the model conversation special tokens, tool use, multiple choice)

# run SFT and eval the model
torchrun --standalone --nproc_per_node=1 -m scripts.chat_sft -- \
    --run="$WANDB_RUN" --resume --save-every=50 \
    --eval-tokens=262144 --chatcore-every=-1
torchrun --standalone --nproc_per_node=1 -m scripts.chat_eval -- -i sft

# chat with the model over CLI! Leave out the -p to chat interactively
# python -m scripts.chat_cli -p "Why is the sky blue?"
