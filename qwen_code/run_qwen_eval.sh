#!/bin/bash
set -e

# Run LawBench evaluation with Qwen Code CLI

TASKS="${1:-}"
CHUNK_START="${2:-0}"
CHUNK_END="${3:-3}"
MODEL_NAME="${4:-glm-4.7}"
PROMPT_TYPE="${5:-both}"

echo "Running LawBench evaluation with Qwen Code CLI"
echo "Tasks: ${TASKS:-all}"
echo "Chunk range: $CHUNK_START to $CHUNK_END"
echo "Model: $MODEL_NAME"
echo "Prompt type: $PROMPT_TYPE"
echo "================================================"

# Set environment variables for qwen CLI
export OPENAI_MODEL="$MODEL_NAME"

# Build python command args
ARGS="--chunk_start $CHUNK_START"
ARGS="$ARGS --chunk_end $CHUNK_END"
ARGS="$ARGS --model_name $MODEL_NAME"
ARGS="$ARGS --prompt_type $PROMPT_TYPE"

# Only add --tasks if TASKS is not empty
if [ -n "$TASKS" ]; then
    ARGS="$ARGS --tasks $TASKS"
fi

# Run the evaluation
python run_qwen_code_baseline.py $ARGS

echo ""
echo "================================================"
echo "Evaluation complete!"
echo "Results saved in results/"
