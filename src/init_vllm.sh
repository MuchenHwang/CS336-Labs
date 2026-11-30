#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DRY_RUN=0

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

available_models() {
  local model_dir
  local model_name
  local found=0

  printf 'available models:\n'
  for model_dir in "$PROJECT_ROOT"/exports/*; do
    [[ -f "$model_dir/config.json" ]] || continue
    model_name="$(basename "$model_dir")"
    model_name="${model_name%-vllm}"
    printf '  %s (%s)\n' "$model_name" "$model_dir"
    found=1
  done
  if ((found == 0)); then
    printf '  (none)\n'
  fi
}

has_option() {
  local option="$1"
  shift
  local argument

  for argument in "$@"; do
    if [[ "$argument" == "$option" || "$argument" == "$option="* ]]; then
      return 0
    fi
  done
  return 1
}

last_option_value() {
  local option="$1"
  shift
  local value=""

  while (($#)); do
    case "$1" in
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

usage() {
  cat <<'EOF'
Usage:
  src/init_vllm.sh [--dry-run] MODEL [--] [vLLM serve arguments...]

MODEL can be any of:
  - an exported model directory
  - a directory under exports/
  - a model name such as tinystories-a100-20k, resolved to
    exports/tinystories-a100-20k-vllm
  - a checkpoint name such as tinystories-a100-20k.pt, resolved to its
    exported vLLM directory

Environment overrides:
  VLLM_HOST                 bind address (default: 0.0.0.0)
  VLLM_PORT                 port (default: 8000)
  VLLM_DTYPE                model dtype (default: float32)
  VLLM_SERVED_MODEL_NAME    API model name (default: exported model name)
  VLLM_LOAD_FORMAT          weight format override (pt or safetensors)
  VLLM_TOKENIZER_MODE       tokenizer backend (default: hf)
  VLLM_BIN                  vLLM executable path
  VLLM_USE_FLASHINFER_SAMPLER
                            1 or 0; auto-disabled when nvcc lacks
                            --compress-mode support

The script automatically uses:
  --load-format pt|safetensors
  --tokenizer-mode hf
  a PyTorch/Triton sampler fallback when FlashInfer JIT is incompatible

Examples:
  src/init_vllm.sh tinystories-a100-20k
  src/init_vllm.sh exports/tinystories-a100-20k-vllm --port 8001
  src/init_vllm.sh tinystories-a100-20k.pt
  VLLM_PORT=9000 src/init_vllm.sh tinystories-a100-20k
EOF
}

if (($# == 0)); then
  usage >&2
  exit 2
fi

case "$1" in
  -h|--help)
    usage
    available_models
    exit 0
    ;;
  --dry-run)
    DRY_RUN=1
    shift
    ;;
esac

if (($# == 0)); then
  die "MODEL is required"
fi
if [[ "$1" == -* ]]; then
  die "unknown launcher option: $1"
fi

MODEL_ARG="$1"
shift
if (($# > 0)) && [[ "$1" == "--" ]]; then
  shift
fi
VLLM_EXTRA_ARGS=("$@")

model_candidates=()
if [[ "$MODEL_ARG" == /* ]]; then
  model_candidates+=("$MODEL_ARG")
else
  model_candidates+=(
    "$PROJECT_ROOT/$MODEL_ARG"
    "$PROJECT_ROOT/exports/$MODEL_ARG"
    "$PROJECT_ROOT/exports/${MODEL_ARG}-vllm"
  )
fi

if [[ "$MODEL_ARG" == *.pt ]]; then
  checkpoint_name="$(basename "$MODEL_ARG" .pt)"
  model_candidates+=(
    "$PROJECT_ROOT/exports/${checkpoint_name}-vllm"
    "$PROJECT_ROOT/exports/$checkpoint_name"
  )
fi

MODEL_DIR=""
for candidate in "${model_candidates[@]}"; do
  if [[ -f "$candidate/config.json" ]]; then
    MODEL_DIR="$candidate"
    break
  fi
done

if [[ -z "$MODEL_DIR" ]]; then
  printf 'error: cannot find an exported vLLM model for %s\n' "$MODEL_ARG" >&2
  if [[ "$MODEL_ARG" == *.pt ]]; then
    available_models >&2
    exit 1
  fi
  available_models >&2
  exit 1
fi

for required_file in \
  config.json \
  tokenizer_config.json \
  vocab.json \
  merges.txt
do
  [[ -f "$MODEL_DIR/$required_file" ]] || {
    die "model directory is missing $required_file: $MODEL_DIR"
  }
done

if [[ -n "${VLLM_LOAD_FORMAT:-}" ]]; then
  LOAD_FORMAT="$VLLM_LOAD_FORMAT"
elif [[ -f "$MODEL_DIR/model.safetensors" ]]; then
  LOAD_FORMAT="safetensors"
elif [[ -f "$MODEL_DIR/pytorch_model.bin" ]]; then
  LOAD_FORMAT="pt"
else
  die "model directory has no model.safetensors or pytorch_model.bin"
fi
[[ "$LOAD_FORMAT" == "pt" || "$LOAD_FORMAT" == "safetensors" ]] || {
  die "VLLM_LOAD_FORMAT must be 'pt' or 'safetensors'"
}

EXTRA_HOST="$(last_option_value --host "${VLLM_EXTRA_ARGS[@]}")"
EXTRA_PORT="$(last_option_value --port "${VLLM_EXTRA_ARGS[@]}")"
HOST="${EXTRA_HOST:-${VLLM_HOST:-0.0.0.0}}"
PORT="${EXTRA_PORT:-${VLLM_PORT:-8000}}"
DTYPE="${VLLM_DTYPE:-float32}"
TOKENIZER_MODE="${VLLM_TOKENIZER_MODE:-hf}"
NETWORK_ARGS=()
if ! has_option --host "${VLLM_EXTRA_ARGS[@]}"; then
  NETWORK_ARGS+=(--host "$HOST")
fi
if ! has_option --port "${VLLM_EXTRA_ARGS[@]}"; then
  NETWORK_ARGS+=(--port "$PORT")
fi
[[ "$PORT" =~ ^[0-9]+$ ]] || die "VLLM_PORT must be an integer"
((PORT >= 1 && PORT <= 65535)) || die "VLLM_PORT must be in [1, 65535]"

MODEL_BASENAME="$(basename "$MODEL_DIR")"
DEFAULT_SERVED_NAME="${MODEL_BASENAME%-vllm}"
SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-$DEFAULT_SERVED_NAME}"
[[ -n "$SERVED_MODEL_NAME" ]] || die "served model name cannot be empty"

if [[ -n "${VLLM_BIN:-}" ]]; then
  VLLM_CMD=("$VLLM_BIN")
elif [[ -x "$PROJECT_ROOT/.venv/bin/vllm" ]]; then
  VLLM_CMD=("$PROJECT_ROOT/.venv/bin/vllm")
elif command -v vllm >/dev/null 2>&1; then
  VLLM_CMD=(vllm)
elif command -v uv >/dev/null 2>&1; then
  VLLM_CMD=(uv run vllm)
else
  die "vllm is not installed; install it or set VLLM_BIN"
fi

# FlashInfer 0.7.x emits --compress-mode=size for its JIT kernels. CUDA
# toolkits before 12.9 do not understand that nvcc option, so use vLLM's
# non-FlashInfer sampler path instead of failing during engine startup.
if [[ -z "${VLLM_USE_FLASHINFER_SAMPLER+x}" ]]; then
  NVCC_BIN="${NVCC:-}"
  if [[ -z "$NVCC_BIN" ]]; then
    NVCC_BIN="$(command -v nvcc || true)"
  fi
  if [[ -z "$NVCC_BIN" && -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    NVCC_BIN="$CUDA_HOME/bin/nvcc"
  fi
  if [[ -z "$NVCC_BIN" && -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC_BIN=/usr/local/cuda/bin/nvcc
  fi
  if [[ -z "$NVCC_BIN" ]]; then
    export VLLM_USE_FLASHINFER_SAMPLER=0
    printf 'warning: nvcc is unavailable; disabling FlashInfer sampler JIT\n' >&2
  elif ! "$NVCC_BIN" --help 2>&1 | grep -q -- '--compress-mode'; then
    export VLLM_USE_FLASHINFER_SAMPLER=0
    printf 'warning: %s lacks --compress-mode support; disabling FlashInfer sampler JIT\n' \
      "$NVCC_BIN" >&2
  fi
fi

COMMAND=(
  "${VLLM_CMD[@]}"
  serve
  "$MODEL_DIR"
  --served-model-name "$SERVED_MODEL_NAME"
  "${NETWORK_ARGS[@]}"
  --load-format "$LOAD_FORMAT"
  --tokenizer-mode "$TOKENIZER_MODE"
  --dtype "$DTYPE"
  "${VLLM_EXTRA_ARGS[@]}"
)

if ((DRY_RUN)); then
  printf 'model: %s\n' "$MODEL_DIR"
  printf 'served model name: %s\n' "$SERVED_MODEL_NAME"
  printf 'load format: %s\n' "$LOAD_FORMAT"
  printf 'endpoint: http://%s:%s/v1\n' "$HOST" "$PORT"
  printf 'command:\n '
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

printf 'starting vLLM model %s on %s:%s\n' \
  "$SERVED_MODEL_NAME" "$HOST" "$PORT"
exec "${COMMAND[@]}"
