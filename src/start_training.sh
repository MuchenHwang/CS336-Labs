#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SESSION="${CS336_TMUX_SESSION:-cs336-train}"
LOG=""
ATTACH=0
REPLACE=0
DRY_RUN=0
EXPORT_ONLY=0
EXPORT_NAME=""
HISTORY_LINES="${CS336_TMUX_HISTORY_LINES:-100000}"
TRAIN_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  src/start_training.sh [launcher options] [-- extra cs336-train arguments]
  src/start_training.sh --export-only [launcher options]

Launcher options:
  --session NAME       tmux session name (default: cs336-train)
  --log PATH           training log path (default: logs/<session>-<timestamp>.log)
  --attach             attach to the new tmux session after starting it
  --replace            kill an existing session with the same name first
  --dry-run            print the command without starting tmux
  --export-name NAME   prefix for the exported model name (default: session)
  --export-only        export the current tmux pane history to --log and exit
  --history-lines N    tmux history lines to export (default: 100000)
  -h, --help           show this help

Training arguments after -- are appended to the default command and can
override its options. A successful run is automatically exported to the
directory configured by CS336_EXPORT_DIR for vLLM. By default, the exported
model name contains the effective max learning rate, batch size, context
length, model dimensions, warmup, and max steps.

Environment defaults:
  CS336_DEVICE, CS336_DATA, CS336_VOCAB, CS336_MERGES, CS336_CACHE,
  CS336_CHECKPOINT, CS336_MAX_STEPS, CS336_WARMUP_STEPS,
  CS336_CONTEXT_LENGTH, CS336_BATCH_SIZE, CS336_D_MODEL,
  CS336_NUM_LAYERS, CS336_NUM_HEADS, CS336_DROPOUT,
  CS336_MAX_LR, CS336_MIN_LR, CS336_EVAL_INTERVAL,
  CS336_EVAL_BATCHES, CS336_CHECKPOINT_INTERVAL, CS336_LOG_INTERVAL,
  CS336_RESUME_FROM, CS336_MAX_TOKENS, CS336_REBUILD_CACHE,
  CS336_EXPORT_NAME, CS336_EXPORT_DIR, CS336_EXPORT_WEIGHT_FORMAT

Examples:
  src/start_training.sh --session pilot --attach

  src/start_training.sh --session pilot -- \
    --batch-size 1 --context-length 64 --max-steps 20 --log-interval 1

  src/start_training.sh --session pilot --export-name pilot-lr1e-3 -- \
    --max-learning-rate 1e-3 --batch-size 16

  src/start_training.sh --session pilot --export-only \
    --log logs/pilot-tmux-history.log
EOF
}

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

last_cli_value() {
  local option="$1"
  local value="$2"
  shift 2

  while (($#)); do
    case "$1" in
      --)
        break
        ;;
      "$option")
        if (($# >= 2)); then
          value="$2"
          shift 2
        else
          shift
        fi
        ;;
      "$option="*)
        value="${1#*=}"
        shift
        ;;
      *)
        shift
        ;;
    esac
  done
  printf '%s' "$value"
}

sanitize_name_fragment() {
  local value="$1"
  value="${value//[^A-Za-z0-9._-]/_}"
  printf '%s' "$value"
}

while (($#)); do
  case "$1" in
    --session)
      (($# >= 2)) || die "--session requires a value"
      SESSION="$2"
      shift 2
      ;;
    --log)
      (($# >= 2)) || die "--log requires a value"
      LOG="$2"
      shift 2
      ;;
    --attach)
      ATTACH=1
      shift
      ;;
    --replace)
      REPLACE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --export-name)
      (($# >= 2)) || die "--export-name requires a value"
      EXPORT_NAME="$2"
      shift 2
      ;;
    --export-only)
      EXPORT_ONLY=1
      shift
      ;;
    --history-lines)
      (($# >= 2)) || die "--history-lines requires a value"
      HISTORY_LINES="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      TRAIN_ARGS=("$@")
      break
      ;;
    *)
      die "unknown launcher option: $1; put training options after --"
      ;;
  esac
done

[[ "$SESSION" =~ ^[A-Za-z0-9_-]+$ ]] || {
  die "session name may only contain letters, digits, '_' and '-'"
}
[[ "$HISTORY_LINES" =~ ^[0-9]+$ ]] || die "history lines must be an integer"

TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
if [[ -z "$LOG" ]]; then
  if ((EXPORT_ONLY)); then
    LOG="logs/${SESSION}-tmux-history-${TIMESTAMP}.log"
  else
    LOG="logs/${SESSION}-${TIMESTAMP}.log"
  fi
fi
if [[ "$LOG" != /* ]]; then
  LOG="$PROJECT_ROOT/$LOG"
fi
mkdir -p "$(dirname "$LOG")"

command -v tmux >/dev/null 2>&1 || die "tmux is not installed"

if ((EXPORT_ONLY)); then
  tmux has-session -t "$SESSION" 2>/dev/null || {
    die "tmux session does not exist: $SESSION"
  }
  {
    printf '\n===== tmux export %s session=%s =====\n' \
      "$(date '+%F %T %Z')" "$SESSION"
    tmux capture-pane \
      -p \
      -J \
      -S "-$HISTORY_LINES" \
      -t "$SESSION:0.0"
  } >> "$LOG"
  printf 'exported tmux history to %s\n' "$LOG"
  exit 0
fi

command -v uv >/dev/null 2>&1 || die "uv is not installed"
if ((DRY_RUN == 0)) && tmux has-session -t "$SESSION" 2>/dev/null; then
  if ((REPLACE)); then
    tmux kill-session -t "$SESSION"
  else
    die "tmux session already exists: $SESSION; use --replace or another --session"
  fi
fi

DEVICE="${CS336_DEVICE:-cuda:0}"
DATA="${CS336_DATA:-data/TinyStoriesV2-GPT4-train.txt}"
VOCAB="${CS336_VOCAB:-vocab.json}"
MERGES="${CS336_MERGES:-merges.txt}"
CACHE="${CS336_CACHE:-data/tinystories_tokens.bin}"
CHECKPOINT="${CS336_CHECKPOINT:-checkpoints/${SESSION}.pt}"
MAX_STEPS="${CS336_MAX_STEPS:-20000}"
WARMUP_STEPS="${CS336_WARMUP_STEPS:-500}"
CONTEXT_LENGTH="${CS336_CONTEXT_LENGTH:-256}"
BATCH_SIZE="${CS336_BATCH_SIZE:-32}"
D_MODEL="${CS336_D_MODEL:-512}"
NUM_LAYERS="${CS336_NUM_LAYERS:-6}"
NUM_HEADS="${CS336_NUM_HEADS:-8}"
DROPOUT="${CS336_DROPOUT:-0.1}"
MAX_LR="${CS336_MAX_LR:-3e-4}"
MIN_LR="${CS336_MIN_LR:-3e-5}"
EVAL_INTERVAL="${CS336_EVAL_INTERVAL:-500}"
EVAL_BATCHES="${CS336_EVAL_BATCHES:-20}"
CHECKPOINT_INTERVAL="${CS336_CHECKPOINT_INTERVAL:-500}"
LOG_INTERVAL="${CS336_LOG_INTERVAL:-10}"
EXPORT_WEIGHT_FORMAT="${CS336_EXPORT_WEIGHT_FORMAT:-pt}"

DEFAULT_ARGS=(
  --device "$DEVICE"
  --data "$DATA"
  --vocab "$VOCAB"
  --merges "$MERGES"
  --cache "$CACHE"
  --token-dtype uint16
  --context-length "$CONTEXT_LENGTH"
  --batch-size "$BATCH_SIZE"
  --d-model "$D_MODEL"
  --num-layers "$NUM_LAYERS"
  --num-heads "$NUM_HEADS"
  --dropout "$DROPOUT"
  --max-steps "$MAX_STEPS"
  --warmup-steps "$WARMUP_STEPS"
  --max-learning-rate "$MAX_LR"
  --min-learning-rate "$MIN_LR"
  --weight-decay 0.01
  --max-grad-norm 1.0
  --eval-interval "$EVAL_INTERVAL"
  --eval-batches "$EVAL_BATCHES"
  --checkpoint-interval "$CHECKPOINT_INTERVAL"
  --log-interval "$LOG_INTERVAL"
  --checkpoint "$CHECKPOINT"
)

if [[ -n "${CS336_RESUME_FROM:-}" ]]; then
  DEFAULT_ARGS+=(--resume-from "$CS336_RESUME_FROM")
fi
if [[ -n "${CS336_MAX_TOKENS:-}" ]]; then
  DEFAULT_ARGS+=(--max-tokens "$CS336_MAX_TOKENS")
fi
if [[ "${CS336_REBUILD_CACHE:-0}" == "1" ]]; then
  DEFAULT_ARGS+=(--rebuild-cache)
fi

# argparse keeps the last occurrence when an option is supplied more than
# once. Resolve every value that affects the export path or model identity.
EXPORT_CHECKPOINT="$(
  last_cli_value --checkpoint "$CHECKPOINT" "${TRAIN_ARGS[@]}"
)"
EXPORT_VOCAB="$(
  last_cli_value --vocab "$VOCAB" "${TRAIN_ARGS[@]}"
)"
EXPORT_MERGES="$(
  last_cli_value --merges "$MERGES" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_MAX_LR="$(
  last_cli_value --max-learning-rate "$MAX_LR" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_BATCH_SIZE="$(
  last_cli_value --batch-size "$BATCH_SIZE" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_CONTEXT_LENGTH="$(
  last_cli_value --context-length "$CONTEXT_LENGTH" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_D_MODEL="$(
  last_cli_value --d-model "$D_MODEL" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_NUM_LAYERS="$(
  last_cli_value --num-layers "$NUM_LAYERS" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_NUM_HEADS="$(
  last_cli_value --num-heads "$NUM_HEADS" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_DROPOUT="$(
  last_cli_value --dropout "$DROPOUT" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_WARMUP_STEPS="$(
  last_cli_value --warmup-steps "$WARMUP_STEPS" "${TRAIN_ARGS[@]}"
)"
EFFECTIVE_MAX_STEPS="$(
  last_cli_value --max-steps "$MAX_STEPS" "${TRAIN_ARGS[@]}"
)"

EXPORT_NAME="${EXPORT_NAME:-${CS336_EXPORT_NAME:-$SESSION}}"
[[ "$EXPORT_NAME" =~ ^[A-Za-z0-9._-]+$ ]] || {
  die "export name may only contain letters, digits, '.', '_' and '-'"
}

HYPERPARAMETER_TAG="lr$(sanitize_name_fragment "$EFFECTIVE_MAX_LR")"
HYPERPARAMETER_TAG+="-bs$(sanitize_name_fragment "$EFFECTIVE_BATCH_SIZE")"
HYPERPARAMETER_TAG+="-ctx$(sanitize_name_fragment "$EFFECTIVE_CONTEXT_LENGTH")"
HYPERPARAMETER_TAG+="-d$(sanitize_name_fragment "$EFFECTIVE_D_MODEL")"
HYPERPARAMETER_TAG+="-l$(sanitize_name_fragment "$EFFECTIVE_NUM_LAYERS")"
HYPERPARAMETER_TAG+="-h$(sanitize_name_fragment "$EFFECTIVE_NUM_HEADS")"
HYPERPARAMETER_TAG+="-do$(sanitize_name_fragment "$EFFECTIVE_DROPOUT")"
HYPERPARAMETER_TAG+="-wu$(sanitize_name_fragment "$EFFECTIVE_WARMUP_STEPS")"
HYPERPARAMETER_TAG+="-steps$(sanitize_name_fragment "$EFFECTIVE_MAX_STEPS")"
EXPORT_MODEL_NAME="${EXPORT_NAME}-${HYPERPARAMETER_TAG}"
EXPORT_DIR="${CS336_EXPORT_DIR:-exports/${EXPORT_MODEL_NAME}-vllm}"

if ((DRY_RUN == 0)); then
  mkdir -p "$PROJECT_ROOT/checkpoints" "$PROJECT_ROOT/exports"
  {
    printf '===== training launch %s =====\n' "$(date '+%F %T %Z')"
    printf 'session=%s\n' "$SESSION"
    printf 'project=%s\n' "$PROJECT_ROOT"
    printf 'log=%s\n' "$LOG"
    printf 'vllm_model_name=%s\n' "$EXPORT_MODEL_NAME"
    printf 'vllm_export=%s\n' "$EXPORT_DIR"
    printf 'vllm_weight_format=%s\n' "$EXPORT_WEIGHT_FORMAT"
    printf 'args='
    printf ' %q' "${DEFAULT_ARGS[@]}" "${TRAIN_ARGS[@]}"
    printf '\n\n'
  } >> "$LOG"
fi

SHELL_COMMAND="cd $(printf '%q' "$PROJECT_ROOT") && set -o pipefail && "
SHELL_COMMAND+="PYTHONUNBUFFERED=1 uv run cs336-train"
for argument in "${DEFAULT_ARGS[@]}" "${TRAIN_ARGS[@]}"; do
  SHELL_COMMAND+=" $(printf '%q' "$argument")"
done
SHELL_COMMAND+=" 2>&1 | tee -a $(printf '%q' "$LOG")"
SHELL_COMMAND+=" && printf '\\n===== exporting checkpoint for vLLM =====\\n'"
SHELL_COMMAND+=" && PYTHONUNBUFFERED=1 uv run cs336-export-vllm"
SHELL_COMMAND+=" --checkpoint $(printf '%q' "$EXPORT_CHECKPOINT")"
SHELL_COMMAND+=" --output $(printf '%q' "$EXPORT_DIR")"
SHELL_COMMAND+=" --vocab $(printf '%q' "$EXPORT_VOCAB")"
SHELL_COMMAND+=" --merges $(printf '%q' "$EXPORT_MERGES")"
SHELL_COMMAND+=" --weight-format $(printf '%q' "$EXPORT_WEIGHT_FORMAT")"
SHELL_COMMAND+=" --overwrite"
SHELL_COMMAND+=" 2>&1 | tee -a $(printf '%q' "$LOG")"

if ((DRY_RUN)); then
  printf 'session: %s\n' "$SESSION"
  printf 'log: %s\n' "$LOG"
  printf 'vllm model name: %s\n' "$EXPORT_MODEL_NAME"
  printf 'vllm export: %s\n' "$EXPORT_DIR"
  printf 'command:\n%s\n' "$SHELL_COMMAND"
  exit 0
fi

tmux new-session \
  -d \
  -s "$SESSION" \
  -c "$PROJECT_ROOT" \
  "$SHELL_COMMAND"
tmux set-window-option -t "$SESSION:0" remain-on-exit on 2>/dev/null || true

printf 'started tmux session: %s\n' "$SESSION"
printf 'training log: %s\n' "$LOG"
printf 'vLLM model name after training: %s\n' "$EXPORT_MODEL_NAME"
printf 'vLLM export after training: %s\n' "$EXPORT_DIR"
printf 'attach: tmux attach-session -t %s\n' "$SESSION"
printf 'follow log: tail -f %s\n' "$LOG"
printf 'export tmux history: %s --session %s --export-only\n' \
  "$0" "$SESSION"
printf 'stop: tmux kill-session -t %s\n' "$SESSION"

if ((ATTACH)); then
  tmux attach-session -t "$SESSION"
fi
