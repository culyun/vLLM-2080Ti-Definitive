#!/usr/bin/env bash
# Build the fork runtime WITHOUT Docker: the pinned upstream wheel (the fork's Docker base, PROJECT_RELEASE.env)
# plus this clone's docker/sm75/patches/*.patch, exactly as docker/sm75/Dockerfile applies them.
# Run inside `nix develop ./nix` (this directory's flake). Venv: $MUSE_ROOT/.venv-def (outside the repo).
set -euo pipefail
: "${MUSE_ROOT:?run inside nix develop ./nix}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE")
VENV="$MUSE_ROOT/.venv-def"
WHEEL="$MUSE_ROOT/wheels/vllm-0.36.0rc1.dev217+g124544149-cp311-abi3-manylinux_2_28_x86_64.whl"
SHA=1ac7ba801b695b687d103be939e47559a053858b6bb843bdfd35a602ce42594f
source "$REPO/PROJECT_RELEASE.env"
[[ "$DOCKER_VLLM_VERSION" == "0.36.0rc1.dev217" && "$DOCKER_UPSTREAM_COMMIT" == 124544149d* ]] || { echo "release env no longer matches the pinned wheel" >&2; exit 2; }
if [[ "${1:-}" == "--patch-only" ]]; then
  [[ -d "$VENV" ]] || { echo "$VENV missing" >&2; exit 2; }
else
  [[ -e "$VENV" ]] && { echo "$VENV exists; remove it yourself to rebuild (or pass --patch-only)" >&2; exit 2; }
  echo "$SHA  $WHEEL" | sha256sum -c -
  uv venv --python "$(command -v python3.12)" "$VENV"
  uv pip install --link-mode=copy --python "$VENV/bin/python" --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match "$WHEEL" safetensors numpy
fi
SP=$(echo "$VENV"/lib/python3.*/site-packages)
# Muse embed_tokens quantisation patch, then the fork's base stack in file order (as the Dockerfile does).
LIST=("$HERE"/patches/01*-*.patch "$REPO"/docker/sm75/patches/*.patch)
# After setup_fork_stages.sh has run, later overlays edit some base-patch files, so the reverse check of those
# base patches no longer matches: then only our local 01* patches are (re)checked.
[[ -d "$VENV/.def-stages" ]] && LIST=("$HERE"/patches/01*-*.patch)
for f in "${LIST[@]}"; do
  printf '%s: ' "$(basename "$f")"
  # Forward must apply. "Already applied" only if the reverse dry-run is clean AND patch did not say "Unreversed"
  # (with --batch, patch -R on an UNPATCHED file prints "Unreversed patch detected! Ignoring -R" and still exits 0).
  if patch --directory="$SP" --strip=1 --batch --forward --fuzz=0 --dry-run < "$f" >/dev/null 2>&1; then
    patch --directory="$SP" --strip=1 --batch --forward --fuzz=0 < "$f" > /tmp/def-patch.out 2>&1 && echo applied || { echo FAILED; cat /tmp/def-patch.out; exit 1; }
  elif out=$(patch --directory="$SP" --strip=1 --batch --reverse --fuzz=0 --dry-run < "$f" 2>&1) && ! grep -q "Unreversed" <<<"$out"; then
    echo "already applied"
  else echo "FAILED (neither applies nor is applied)"; exit 1; fi
done
"$VENV/bin/python" -I -c "import torch;print(torch.__version__,torch.version.cuda,torch.cuda.device_count())"
echo "fork runtime ready: $VENV"
