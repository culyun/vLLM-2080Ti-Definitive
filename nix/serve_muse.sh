#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B NVFP4 TP2 from the fork runtime venv (.venv-def). Owner-present (NVLink/NCCL).
# Usage: nix/serve_muse.sh --owner-present [MAX_LEN]   Env: VISION(0|1) IMAGES(4) IMAGE_TOKENS(1024 per image) PORT UTIL MAX_SEQS(16) SPEC(0|1) SPEC_TOKENS SPEC_ATTN(drafter backend, e.g. TRITON_ATTN) MAX3D(Triton split-K max query len, 8) ATTN(TRITON_ATTN) DEVSHELL(build = nvcc+ninja for FlashInfer JIT; default = runtime only) EAGER(0 default: graphs) NUMA_NODE MODEL DRAFT EXTRA_ARGS
# Stop: systemctl --user stop def-muse-serve (never pkill -f)
# Fastest measured: PROFILE=fast nix/serve_muse.sh --owner-present 40960
set -euo pipefail
[[ "${1:-}" == "--owner-present" ]] || { echo "needs --owner-present" >&2; exit 2; }; shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# PROFILE=fast = fastest measured config (2026-12-20): FlashInfer target attention, Humming NVFP4 linears,
# DFlash2 with the drafter on Triton (CUDA-graph captured), 4 seqs, prefix cache. Individual env vars still override.
if [[ "${PROFILE:-}" == "fast" ]]; then
  : "${UTIL:=0.92}" "${ATTN:=FLASHINFER}" "${SPEC:=1}" "${SPEC_ATTN:=TRITON_ATTN}" "${MAX_SEQS:=4}"
  : "${EXTRA_ARGS:=--max-num-batched-tokens 4096 --enable-prefix-caching --linear-backend humming}"
fi
MUSE_ROOT=${MUSE_ROOT:-$HOME/ai/muse-tp2}
MODEL=${MODEL:-/mnt/nvme-1t-01/models/Muse-Glimmer-1.5-30B-NVFP4}
DRAFT=${DRAFT:-/mnt/nvme-1t-01/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}
LOG=${LOG:-$HOME/ai/v100-vllm/results/muse/def-serve-$(date +%Y%m%d-%H%M%S).log}; mkdir -p "$(dirname "$LOG")"
ARGS=(serve "$MODEL" --served-model-name muse-glimmer --tensor-parallel-size 2 --dtype half
  --max-model-len "${1:-40960}" --gpu-memory-utilization "${UTIL:-0.88}" --max-num-seqs "${MAX_SEQS:-16}"
  --host 127.0.0.1 --port "${PORT:-8000}" --enable-auto-tool-choice --tool-call-parser muse_glimmer
  --reasoning-parser muse_glimmer --attention-backend "${ATTN:-TRITON_ATTN}" --no-enable-prefix-caching)
# VISION=1: keep the vision tower (needs a checkpoint whose vision weights are fp16-safe, e.g. the hybrid built by
# ~/ai/v100-vllm/tools/muse/vision/build_vision_fp16_checkpoint.py); IMAGES = images per prompt (4).
if [[ "${VISION:-0}" == "1" ]]; then ARGS+=(--limit-mm-per-prompt "{\"image\":${IMAGES:-4},\"video\":0}" --mm-processor-kwargs "{\"images_kwargs\":{\"max_image_tokens\":${IMAGE_TOKENS:-1024}}}"); else ARGS+=(--language-model-only); fi
[[ "${EAGER:-0}" == "1" ]] && ARGS+=(--enforce-eager)
[[ "${SPEC:-0}" == "1" ]] && ARGS+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":${SPEC_TOKENS:-15}${SPEC_ATTN:+,\"attention_backend\":\"$SPEC_ATTN\"}}")
# shellcheck disable=SC2206
ARGS+=(${EXTRA_ARGS:-})
NUMA=(); [[ -n "${NUMA_NODE:-}" ]] && NUMA=(numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE")
printf -v CMD '%q ' "${ARGS[@]}"
nvidia-smi --query-gpu=index,name,memory.used,power.limit --format=csv
systemd-run --user --unit=def-muse-serve --collect -p MemoryMax="${MEM_MAX:-100G}" -p MemorySwapMax=0 -E VLLM_LOGGING_LEVEL=INFO -E VLLM_MAX_3D_QUERY_LEN="${MAX3D:-8}" \
  "${NUMA[@]}" bash -c "cd '$HERE' && nix develop .#${DEVSHELL:-build} -c bash -c '\$MUSE_ROOT/.venv-def/bin/vllm $CMD' > '$LOG' 2>&1"
echo "started def-muse-serve on 127.0.0.1:${PORT:-8000}; log $LOG"
