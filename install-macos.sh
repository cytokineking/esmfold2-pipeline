#!/bin/bash
# Native arm64 PyTorch/MPS installer for the ESMFold2 design runtime.
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: ./install-macos.sh [options]

Options:
  --prefix DIRECTORY         Install root. Default: $HOME/esmfold2-mac
  --ariax-formers-source SPEC
                             pip spec or local checkout for ariax-formers.
                             Default: git+https://github.com/cytokineking/ariax-formers.git
  --no-ariax-formers         Skip ariax-formers install (stock PyTorch/MPS fallback).
  --with-mol1                Install Mol-1 validator (cf-af3 + weights; default).
  --no-mol1                  Skip Mol-1 validator install.
  --mol1-weights-dir DIR     Mol-1 weights directory. Default: $HOME/.cache/localfold
  --skip-mol1-weights        Build cf-af3 without downloading mol1.int8.bin.zst.
  --mol1-ref REF             Override pinned sokrypton/colabfold-metal commit/tag
                             (e.g. once an upstream FP16 diffusion fix merges).
  --protenix-data DIRECTORY  Optional Protenix V2 evaluator data root containing
                             checkpoint/protenix-v2.pt.
  -h, --help                 Show this help.

Install the single-worker Apple Silicon design runtime (Python 3.12),
ariax-formers (best-effort), and the default Mol-1 validator (cf-af3 Metal),
then check Metal access. Requires git and uv (plus Xcode Command Line Tools for
building cf-af3). ESMFold2 weights are downloaded on first use; reuse a cache by
setting HF_HOME. Common Protenix chemical data are read from common/ in
--protenix-data or fetched on first use.
USAGE
}
fail() { printf 'esmfold2-mac: %s\n' "$*" >&2; exit 1; }

prefix="${ESMFOLD2_INSTALL_PREFIX:-$HOME/esmfold2-mac}"
assets_dir=
install_ariax_formers="${ESMFOLD2_INSTALL_ARIAX_FORMERS:-1}"
ariax_formers_source="${ESMFOLD2_ARIAX_FORMERS_SOURCE:-git+https://github.com/cytokineking/ariax-formers.git}"
install_mol1="${ESMFOLD2_INSTALL_MOL1:-1}"
mol1_weights_dir="${ESMFOLD2_MOL1_WEIGHTS_DIR:-${LOCALFOLD_WEIGHTS_DIR:-$HOME/.cache/localfold}}"
mol1_ref="${ESMFOLD2_MOL1_REF:-}"
fetch_mol1_weights="${ESMFOLD2_FETCH_MOL1_WEIGHTS:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) [[ -n "${2:-}" ]] || fail "--prefix needs a directory"; prefix="$2"; shift 2 ;;
    --ariax-formers-source) [[ -n "${2:-}" ]] || fail "--ariax-formers-source needs a spec"; ariax_formers_source="$2"; shift 2 ;;
    --no-ariax-formers) install_ariax_formers=0; shift ;;
    --with-mol1) install_mol1=1; shift ;;
    --no-mol1) install_mol1=0; shift ;;
    --mol1-weights-dir) [[ -n "${2:-}" ]] || fail "--mol1-weights-dir needs a directory"; mol1_weights_dir="$2"; shift 2 ;;
    --skip-mol1-weights) fetch_mol1_weights=0; shift ;;
    --mol1-ref) [[ -n "${2:-}" ]] || fail "--mol1-ref needs a git ref"; mol1_ref="$2"; shift 2 ;;
    --protenix-data) [[ -n "${2:-}" ]] || fail "--protenix-data needs a directory"; assets_dir="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; fail "unknown argument: $1" ;;
  esac
done

[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || fail "use a native arm64 shell on Apple Silicon"
command -v git >/dev/null || fail "git is required"
command -v uv >/dev/null || fail "install uv, then rerun (e.g. brew install uv)"

source_dir=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd -P)
esm_dir="$prefix/esm"
esm_ref=ba4d7124864eed323a93bf3cfefcd958f573b75a
if [[ ! -e "$esm_dir" ]]; then
  staging=$(mktemp -d "$prefix/.esm-source.XXXXXX")
  trap 'rm -rf "$staging"' EXIT
  git -C "$staging" init -q
  git -C "$staging" fetch -q --depth 1 https://github.com/Biohub/esm.git "$esm_ref"
  git -C "$staging" checkout -q --detach FETCH_HEAD
  mv "$staging" "$esm_dir"
  trap - EXIT
fi
[[ $(git -C "$esm_dir" rev-parse HEAD) == "$esm_ref" ]] && git -C "$esm_dir" diff --quiet HEAD -- \
  || fail "expected an unmodified ESM checkout at $esm_ref; choose a separate --prefix"
venv="$prefix/venv"
if [[ ! -e "$venv" ]]; then uv venv --python 3.12 "$venv"; fi
[[ -x "$venv/bin/python" ]] || fail "existing venv is incomplete; choose a separate --prefix"
"$venv/bin/python" -c 'import platform, sys; sys.exit(not (sys.version_info[:2] == (3, 12) and platform.machine() == "arm64"))' \
  || fail "expected a native Python 3.12 environment; choose a separate --prefix"

uv pip install --python "$venv/bin/python" \
  --constraints "$source_dir/requirements/apple-mps-py312.txt" \
  --overrides "$source_dir/requirements/apple-transformers.txt" \
  "$source_dir" -e "$esm_dir" psutil

if [[ "$install_ariax_formers" -eq 1 ]]; then
  printf 'esmfold2-mac: installing ariax-formers (%s)\n' "$ariax_formers_source"
  afm_install_args=(--python "$venv/bin/python"
    --constraints "$source_dir/requirements/apple-mps-py312.txt"
    --overrides "$source_dir/requirements/apple-transformers.txt")
  if [[ -d "$ariax_formers_source" ]]; then
    afm_install_args+=(-e "$ariax_formers_source")
  else
    afm_install_args+=("$ariax_formers_source")
  fi
  if ! uv pip install "${afm_install_args[@]}"; then
    printf 'esmfold2-mac: warning: ariax-formers install failed; continuing with stock PyTorch/MPS fallback\n' >&2
  fi
else
  printf 'esmfold2-mac: skipping ariax-formers (--no-ariax-formers)\n'
fi

mol1_bin="$prefix/tools/cf-af3"
if [[ "$install_mol1" -eq 1 ]]; then
  mol1_args=("--weights-dir=$mol1_weights_dir")
  if [[ "$fetch_mol1_weights" -ne 1 ]]; then
    mol1_args+=(--no-fetch-weights)
  fi
  if [[ -n "$mol1_ref" ]]; then
    mol1_args+=("--ref=$mol1_ref")
  fi
  printf 'esmfold2-mac: installing Mol-1 validator (cf-af3 Metal -> %s)\n' "$mol1_bin"
  ESMFOLD2_TOOLS_DIR="$prefix/tools" bash "$source_dir/scripts/install_mol1.sh" "${mol1_args[@]}"
  printf 'esmfold2-mac: note: check upstream sokrypton/colabfold-metal FP16 diffusion fix status before production Apple Silicon Mol-1 runs; pass --mol1-ref <commit> to adopt a newer upstream revision.\n'
else
  printf 'esmfold2-mac: skipping Mol-1 validator (--no-mol1)\n'
fi

{
  printf 'export ESMFOLD2_PIPELINE_DEVICE=mps\nexport ESMFOLD2_PIPELINE_DESIGN_BACKEND=local\n'
  printf 'export ESM_REPO=%q\n' "$esm_dir"
  printf 'export PATH=%q:"$PATH"\n' "$venv/bin"
  printf 'if [ -z "${HF_HOME:-}" ]; then export HF_HOME=%q; fi\n' "$prefix/huggingface"
  if [[ "$install_mol1" -eq 1 ]]; then
    printf 'export CF_AF3_BIN=%q\n' "$mol1_bin"
    printf 'export LOCALFOLD_WEIGHTS_DIR=%q\n' "$mol1_weights_dir"
  fi
} > "$prefix/env.sh"
source "$prefix/env.sh"
"$venv/bin/esmfold2-pipeline" check-env --esm-repo "$ESM_REPO" --local-runtime
if [[ -n "$assets_dir" ]]; then
  "$source_dir/scripts/install-macos-protenix.sh" "$prefix" "$assets_dir"
fi
if [[ -f "$prefix/protenix-env.sh" ]]; then
  printf 'source %q\n' "$prefix/protenix-env.sh" >> "$prefix/env.sh"
fi
printf 'To use this environment: source %q\n' "$prefix/env.sh"
