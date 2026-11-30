#!/usr/bin/env bash
set -euo pipefail

die() {
  printf 'error: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage:
  src/inference.sh [options] PROMPT...
  src/inference.sh [options] -        # read the prompt from stdin

Options:
  --model MODEL          served model name (default: auto-detect from /v1/models)
  --host HOST            API host (default: 127.0.0.1)
  --port PORT            API port (default: 8000)
  --base-url URL         complete OpenAI-compatible base URL
  --max-tokens N         maximum generated tokens (default: 100)
  --temperature VALUE    sampling temperature (default: 0.0)
  --top-p VALUE          nucleus sampling probability (default: 1.0)
  --dry-run              print the request without calling the server
  -h, --help             show this help

Environment overrides:
  VLLM_MODEL             served model name
  VLLM_API_BASE          complete base URL, such as http://127.0.0.1:8000/v1
  VLLM_CLIENT_HOST       API host when VLLM_API_BASE is unset
  VLLM_PORT              API port (default: 8000)
  VLLM_API_KEY           bearer token for the API
  VLLM_MAX_TOKENS        maximum generated tokens
  VLLM_TEMPERATURE       sampling temperature
  VLLM_TOP_P             nucleus sampling probability
  VLLM_REQUEST_TIMEOUT   request timeout in seconds (default: 120)

Examples:
  src/inference.sh "Once upon a time"
  src/inference.sh --model tinystories-a100-20k "Once upon a time"
  VLLM_PORT=8001 src/inference.sh --max-tokens 50 "Once upon a time"
  printf 'Once upon a time\n' | src/inference.sh -
EOF
}

MODEL="${VLLM_MODEL:-}"
CLIENT_HOST="${VLLM_CLIENT_HOST:-127.0.0.1}"
PORT="${VLLM_PORT:-8000}"
API_BASE="${VLLM_API_BASE:-}"
MAX_TOKENS="${VLLM_MAX_TOKENS:-100}"
TEMPERATURE="${VLLM_TEMPERATURE:-0.0}"
TOP_P="${VLLM_TOP_P:-1.0}"
REQUEST_TIMEOUT="${VLLM_REQUEST_TIMEOUT:-120}"
DRY_RUN=0
PROMPT_PARTS=()

while (($#)); do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --model)
      (($# >= 2)) || die "--model requires a value"
      MODEL="$2"
      shift 2
      ;;
    --host)
      (($# >= 2)) || die "--host requires a value"
      CLIENT_HOST="$2"
      shift 2
      ;;
    --port)
      (($# >= 2)) || die "--port requires a value"
      PORT="$2"
      shift 2
      ;;
    --base-url)
      (($# >= 2)) || die "--base-url requires a value"
      API_BASE="$2"
      shift 2
      ;;
    --max-tokens)
      (($# >= 2)) || die "--max-tokens requires a value"
      MAX_TOKENS="$2"
      shift 2
      ;;
    --temperature)
      (($# >= 2)) || die "--temperature requires a value"
      TEMPERATURE="$2"
      shift 2
      ;;
    --top-p)
      (($# >= 2)) || die "--top-p requires a value"
      TOP_P="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --)
      shift
      PROMPT_PARTS+=("$@")
      break
      ;;
    -)
      PROMPT_PARTS+=("-")
      shift
      ;;
    -*)
      die "unknown option: $1"
      ;;
    *)
      PROMPT_PARTS+=("$1")
      shift
      ;;
  esac
done

if ((${#PROMPT_PARTS[@]} == 0)); then
  usage >&2
  exit 2
fi

PROMPT="${PROMPT_PARTS[*]}"
if [[ "$PROMPT" == "-" ]]; then
  IFS= read -r -d '' PROMPT || true
fi
[[ -n "$PROMPT" ]] || die "prompt cannot be empty"

if [[ -z "$API_BASE" ]]; then
  API_BASE="http://${CLIENT_HOST}:${PORT}/v1"
fi
API_BASE="${API_BASE%/}"

[[ "$PORT" =~ ^[0-9]+$ ]] || die "port must be an integer"
((PORT >= 1 && PORT <= 65535)) || die "port must be in [1, 65535]"
[[ "$MAX_TOKENS" =~ ^[0-9]+$ ]] || die "max tokens must be an integer"
((MAX_TOKENS > 0)) || die "max tokens must be positive"
[[ "$TEMPERATURE" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  die "temperature must be a non-negative number"
}
[[ "$TOP_P" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
  die "top-p must be a number in (0, 1]"
}
[[ "$REQUEST_TIMEOUT" =~ ^[0-9]+$ ]] || {
  die "request timeout must be an integer"
}
((REQUEST_TIMEOUT > 0)) || die "request timeout must be positive"

command -v curl >/dev/null 2>&1 || die "curl is not installed"
command -v jq >/dev/null 2>&1 || die "jq is not installed"
jq -en --argjson top_p "$TOP_P" \
  '$top_p > 0 and $top_p <= 1' >/dev/null || {
  die "top-p must be in (0, 1]"
}

CURL_AUTH_ARGS=()
if [[ -n "${VLLM_API_KEY:-}" ]]; then
  CURL_AUTH_ARGS+=(-H "Authorization: Bearer ${VLLM_API_KEY}")
fi

curl_get() {
  local url="$1"
  curl \
    --silent \
    --show-error \
    --fail-with-body \
    --max-time "$REQUEST_TIMEOUT" \
    "${CURL_AUTH_ARGS[@]}" \
    "$url"
}

curl_post_json() {
  local url="$1"
  local payload="$2"
  curl \
    --silent \
    --show-error \
    --fail-with-body \
    --max-time "$REQUEST_TIMEOUT" \
    -H "Content-Type: application/json" \
    "${CURL_AUTH_ARGS[@]}" \
    --data "$payload" \
    "$url"
}

if [[ -z "$MODEL" ]]; then
  if ((DRY_RUN)); then
    MODEL="<auto-detected>"
  else
    if ! MODEL_RESPONSE="$(curl_get "$API_BASE/models")"; then
      die "cannot list models from $API_BASE/models; is vLLM running?"
    fi
    MODEL_COUNT="$(
      jq -er '(.data | length) // 0' <<<"$MODEL_RESPONSE"
    )" || die "invalid response from $API_BASE/models"
    ((MODEL_COUNT > 0)) || die "the vLLM server has no served model"
    if ((MODEL_COUNT > 1)); then
      AVAILABLE="$(
        jq -r '[.data[].id] | join(", ")' <<<"$MODEL_RESPONSE"
      )"
      die "multiple models are served; use --model MODEL (available: $AVAILABLE)"
    fi
    MODEL="$(jq -er '.data[0].id' <<<"$MODEL_RESPONSE")" || {
      die "invalid served model response"
    }
  fi
fi

PAYLOAD="$(
  jq -nc \
    --arg model "$MODEL" \
    --arg prompt "$PROMPT" \
    --argjson max_tokens "$MAX_TOKENS" \
    --argjson temperature "$TEMPERATURE" \
    --argjson top_p "$TOP_P" \
    '{
      model: $model,
      prompt: $prompt,
      max_tokens: $max_tokens,
      temperature: $temperature,
      top_p: $top_p,
      stream: false
    }'
)"

if ((DRY_RUN)); then
  printf 'endpoint: %s/completions\n' "$API_BASE"
  printf 'model: %s\n' "$MODEL"
  printf 'payload:\n%s\n' "$PAYLOAD"
  exit 0
fi

if ! RESPONSE="$(
  curl_post_json "$API_BASE/completions" "$PAYLOAD"
)"; then
  [[ -z "${RESPONSE:-}" ]] || printf '%s\n' "$RESPONSE" >&2
  die "completion request failed"
fi

if ! jq -e '
  (.choices | type == "array") and
  (.choices | length > 0) and
  (.choices[0].text | type == "string")
' >/dev/null <<<"$RESPONSE"; then
  printf '%s\n' "$RESPONSE" >&2
  die "unexpected completion response"
fi

jq -r '.choices[0].text' <<<"$RESPONSE"
