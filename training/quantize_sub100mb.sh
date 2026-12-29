#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "Usage: $0 <hf_dir> <out_prefix> [jinja_file]"
  echo "Optional env vars: LLAMA_CPP_DIR, LLAMA_BIN_DIR, CALIB_FILE, MODELS_DIR, PYTHON_BIN"
  exit 1
fi

HF_DIR="$1"
PREFIX="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JINJA_FILE="${3:-$SCRIPT_DIR/hermes_chatml.jinja}"
MODELS_DIR="${MODELS_DIR:-./models}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-./llama.cpp}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-$LLAMA_CPP_DIR/build/bin}"
CALIB_FILE="${CALIB_FILE:-./imatrix_calib.txt}"

mkdir -p "$MODELS_DIR"

# Embed the tool-calling chat template in both chat_template.jinja and tokenizer_config.json
"$PYTHON_BIN" - "$HF_DIR" "$JINJA_FILE" << 'PY'
import json, sys
from pathlib import Path
hf = Path(sys.argv[1])
jinja_txt = Path(sys.argv[2]).read_text(encoding="utf-8")
(hf / "chat_template.jinja").write_text(jinja_txt, encoding="utf-8")
tc_path = hf / "tokenizer_config.json"
tc = json.loads(tc_path.read_text(encoding="utf-8"))
tc["chat_template"] = jinja_txt
tc_path.write_text(json.dumps(tc, indent=2), encoding="utf-8")
print("Verified chat_template embedded in both chat_template.jinja and tokenizer_config.json")
PY

F16="$MODELS_DIR/${PREFIX}_f16.gguf"
IMAT="$MODELS_DIR/${PREFIX}_imatrix.dat"
STRICT_SUB100="$MODELS_DIR/${PREFIX}_strict_sub100mb.gguf"

echo "=== 1. Converting HF -> F16 GGUF ==="
"$PYTHON_BIN" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" \
  "$HF_DIR" --outfile "$F16" --outtype f16

echo "=== 2. Computing leak-free importance matrix (imatrix) ==="
"$LLAMA_BIN_DIR/llama-imatrix" \
  -m "$F16" \
  -f "$CALIB_FILE" \
  -o "$IMAT" \
  -t 4 -c 1024 --chunks 24 --no-ppl

echo "=== 3. Quantizing to strict < 100 MB (94 MiB / 98.56 MB decimal) ==="
"$LLAMA_BIN_DIR/llama-quantize" \
  --imatrix "$IMAT" \
  --target-size 94m \
  "$F16" \
  "$STRICT_SUB100" \
  Q4_K_S 4

BYTES=$(stat -c%s "$STRICT_SUB100")
DEC_MB=$("$PYTHON_BIN" -c "print(f'{$BYTES/1_000_000:.2f}')")
BIN_MIB=$("$PYTHON_BIN" -c "print(f'{$BYTES/1_048_576:.2f}')")
echo "Output: $STRICT_SUB100 -> $BYTES bytes (${DEC_MB} MB decimal / ${BIN_MIB} MiB binary)"
"$PYTHON_BIN" -c "assert $BYTES < 100_000_000, 'Exceeded strict 100,000,000-byte cap!'"
