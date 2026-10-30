#!/bin/bash
# Tải ChatGLM3-6B + bge-large-en-v1.5 từ Hugging Face, build llama.cpp (CUDA) và chuyển ChatGLM3 sang GGUF q8_0 / bf16.
# usage: bash scripts/setup_llm.sh
set -e
source "$(dirname "$0")/env.sh"
mkdir -p "$RLFE_MODEL_DIR"
dl_repo() { repo=$1; dst=$2; mkdir -p "$dst"
  python - "$repo" > "$dst/_files.txt" <<'EOF'
import json, sys, urllib.request
d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{sys.argv[1]}"))
for s in d["siblings"]: print(s["rfilename"])
EOF
  for f in $(cat "$dst/_files.txt"); do
    case "$f" in *.bin|*.h5|*.onnx|*.ot|*.msgpack|onnx/*|openvino/*) continue;; esac
    mkdir -p "$dst/$(dirname "$f")"
    for t in 1 2 3 4 5; do curl -sSL -C - --retry 5 -o "$dst/$f" "https://huggingface.co/$repo/resolve/main/$f" && break; sleep 5; done
  done
}
dl_repo THUDM/chatglm3-6b "$RLFE_MODEL_DIR/chatglm3-6b"
dl_repo BAAI/bge-large-en-v1.5 "$RLFE_MODEL_DIR/bge-large-en-v1.5"
[ -d "$LLAMA_CPP_DIR" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
cd "$LLAMA_CPP_DIR"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF
cmake --build build -j 12 --target llama-server llama-cli llama-quantize llama-tokenize
pip install ./gguf-py
python convert_hf_to_gguf.py "$RLFE_MODEL_DIR/chatglm3-6b" --outtype q8_0 --outfile "$RLFE_MODEL_DIR/chatglm3-6b-q8_0.gguf"
python convert_hf_to_gguf.py "$RLFE_MODEL_DIR/chatglm3-6b" --outtype bf16 --outfile "$RLFE_MODEL_DIR/chatglm3-6b-bf16.gguf"
