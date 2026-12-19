#!/usr/bin/env bash
# Native (no Docker) reproduction of docker/sm75/Dockerfile up to the validated `nemo-runtime` stage
# (the default v0.3.6 output per upstream PR #316; the later Qwen4/DeepSeek/Flash-Next chain fails on dev217, issue #315).
# Stages, in Dockerfile order, each guarded by a stamp in the venv so a rerun skips finished steps:
#   runtime:  FlashQLA legacy GDN extension (nvcc sm_75) + docker/sm75/patches/*.patch (setup_fork_venv.sh does the patches)
#   inkling:  lvb-s/vllm-inkling-sm75 overlay + 2 upstream files + inkling patches + humming-nvfp4-gemm2.patch
#   nemo:     mistral_large5 from vLLM 57966bc2 + nemo patches + sm75 helper modules + mistral_common 2.0.0rc1
# Every download is pinned by the Dockerfile's sha256. Run inside `nix develop ./nix#build` (nvcc 13.0, gcc 15, ninja, uv).
# Usage: nix/setup_fork_stages.sh [all|flashqla|inkling|nemo]
set -euo pipefail
: "${MUSE_ROOT:?run inside nix develop ./nix#build}"
command -v nvcc >/dev/null && command -v uv >/dev/null || { echo "need nvcc + uv (nix develop ./nix#build)" >&2; exit 2; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE"); D="$REPO/docker/sm75"
VENV=${VENV:-$MUSE_ROOT/.venv-def}; PY="$VENV/bin/python"
SP=$(echo "$VENV"/lib/python3.*/site-packages); DOC="$VENV/share/doc/vllm-sm75"; STAMP="$VENV/.def-stages"
SRC="$MUSE_ROOT/def-sources"; mkdir -p "$SRC" "$DOC" "$STAMP"
export MAX_JOBS=${MAX_JOBS:-8} TORCH_CUDA_ARCH_LIST=7.5 PATH="$VENV/bin:$PATH"
export UV_CACHE_DIR="$MUSE_ROOT/uv-cache"
STAGE=${1:-all}

fetch() { # url sha256 dest
  if [[ ! -f "$3" ]] || ! echo "$2  $3" | sha256sum -c --status -; then curl -fL --retry 3 -o "$3.part" "$1" && mv "$3.part" "$3"; fi
  echo "$2  $3" | sha256sum -c -
}
# Dry-run first so a failing patch never leaves a half-applied file set behind.
P() { patch --directory="$SP" --strip=1 --batch --forward --fuzz=0 --dry-run < "$1" >/dev/null || { echo "PATCH DOES NOT APPLY: $1" >&2; patch --directory="$SP" --strip=1 --batch --forward --fuzz=0 --dry-run < "$1" | tail -20 >&2; exit 1; }
      patch --directory="$SP" --strip=1 --batch --forward --fuzz=0 < "$1"; }
done_() { [[ -f "$STAMP/$1" ]] && { echo "stage $1: done earlier (stamp $STAMP/$1)"; return 0; }; return 1; }

flashqla() {
  done_ flashqla && return
  "$PY" -I -c 'import ninja' 2>/dev/null || uv pip install --python "$PY" ninja
  b=$(mktemp -d); cp "$REPO"/tools/flashqla_sm75_patches/* "$b/"
  "$PY" -c 'import sys; from torch.utils.cpp_extension import load; load(name="flash_qla_legacy_gdn", sources=[sys.argv[1]+"/gdn_forward.cu"], build_directory=sys.argv[1], extra_cuda_cflags=["-O3"], extra_cflags=["-O3"])' "$b"
  install -m 0644 "$b/flash_qla_legacy_gdn.so" "$SP/flash_qla_legacy_gdn.so"
  install -m 0644 "$b/sm_legacy.py" "$SP/vllm_sm75_flashqla.py"
  install -m 0644 "$D/flashqla-LICENSE" "$DOC/flashqla-LICENSE"; install -m 0644 "$REPO/LICENSE" "$DOC/LICENSE"
  (cd "$SP" && "$PY" -c 'from vllm_sm75_flashqla import _validate_extension; import flash_qla_legacy_gdn; _validate_extension(flash_qla_legacy_gdn)')
  rm -rf "$b"; touch "$STAMP/flashqla"; echo "stage flashqla: ok"
}

inkling() {
  done_ inkling && return
  local s="$SRC/inkling"; mkdir -p "$s"
  fetch https://codeload.github.com/lvb-s/vllm-inkling-sm75/tar.gz/811e9b7f40fd9c6990a6b7ed2a1016ef050f0c36 0a9c5e743c075c728dea20c2d3fca1b23ac7da09324bcc4e74302c1a036ec6f1 "$s/community.tar.gz"
  fetch https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/LICENSE c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4 "$s/LICENSE"
  fetch https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/vllm/models/inkling2/nvidia/ops/trtllm_bmm.cu 3a2e4fb5da0bbd22fff2e79e94eaee799f31bb1716d572716122fa79806e9edc "$s/trtllm_bmm.cu"
  fetch https://raw.githubusercontent.com/vllm-project/vllm/a289c722dd59a0e74bf77e005a7077676c320f5c/vllm/models/inkling2/speculator_config.py 3a61c82dfb35c386e125dd96354b8ee600df7788cf9874e7af8169cb8764c018 "$s/speculator_config.py"
  local c=vllm-inkling-sm75-811e9b7f40fd9c6990a6b7ed2a1016ef050f0c36
  tar -xf "$s/community.tar.gz" -C "$SP" --strip-components=2 "$c/overlay/vllm/models/inkling2"
  install -m 0644 "$s/trtllm_bmm.cu" "$SP/vllm/models/inkling2/nvidia/ops/"
  install -m 0644 "$s/speculator_config.py" "$SP/vllm/models/inkling2/"
  tar -xOf "$s/community.tar.gz" "$c/LICENSE" > "$DOC/inkling-sm75-LICENSE"; install -m 0644 "$s/LICENSE" "$DOC/inkling-upstream-LICENSE"
  P "$D/inkling/inkling-v0.34.0.patch"; P "$D/inkling/inkling-dflash2.patch"; P "$D/humming-nvfp4-gemm2.patch"
  "$PY" -m compileall -q "$SP/vllm/models/inkling2"
  touch "$STAMP/inkling"; echo "stage inkling: ok"
}

nemo() {
  done_ nemo && return
  local s="$SRC/nemo"; mkdir -p "$s"
  fetch https://codeload.github.com/vllm-project/vllm/tar.gz/57966bc23dac7b3d50472cafc3ef7a5cd503ce71 c24793013013b2c042046c21ca27ba57c247ffe9d759212c43c83b8893aed045 "$s/vllm.tar.gz"
  fetch https://files.pythonhosted.org/packages/41/6d/76733c51da0c8a500041c6b8b1dfa68c79cbec67246db08297d539b6cbed/mistral_common-2.0.0rc1-py3-none-any.whl 84121c13c9458ab14a269df717583ebf7da3266c8409d0154efb6aaf2d89e634 "$s/mistral_common-2.0.0rc1-py3-none-any.whl"
  local v=vllm-57966bc23dac7b3d50472cafc3ef7a5cd503ce71 m="$SP/vllm/models/mistral/mistral_large5/nvidia"
  tar -xf "$s/vllm.tar.gz" -C "$SP" --strip-components=1 "$v/vllm/models/mistral/mistral_large5" "$v/vllm/models/mistral/common/layer_pattern.py"
  for n in upstream sm75 mtp host-kv prefill fp8 pipeline nvfp4 vision; do P "$D/nemo/$n.patch"; done
  install -m 0644 "$D/nemo/sm75_prefill.py" "$D/nemo/sm75_indexer.py" "$m/"
  install -m 0644 "$D/qwen4/qsa_nvfp4.py" "$m/sm75_nvfp4.py"
  install -m 0644 "$D/nemo/nemo_kv_spill.py" "$SP/vllm/v1/worker/"
  install -m 0644 "$D/qwen-flash/kv_spill.py" "$SP/vllm/v1/worker/gguf_kv_spill.py"
  tar -xOf "$s/vllm.tar.gz" "$v/LICENSE" > "$DOC/nemo-upstream-LICENSE"
  uv pip install --python "$PY" --no-deps --offline "$s/mistral_common-2.0.0rc1-py3-none-any.whl"
  "$PY" -m compileall -q "$SP/vllm/models/mistral/mistral_large5" "$SP/vllm/v1/worker/nemo_kv_spill.py"
  touch "$STAMP/nemo"; echo "stage nemo: ok"
}

case "$STAGE" in
  all) flashqla; inkling; nemo ;;
  flashqla|inkling|nemo) "$STAGE" ;;
  *) echo "usage: $0 [all|flashqla|inkling|nemo]" >&2; exit 2 ;;
esac
"$PY" -I -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
ls "$STAMP"
