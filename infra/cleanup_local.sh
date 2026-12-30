#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DEEP_CLEAN="false"
if [[ $# -gt 1 ]]; then
  echo "ERROR: Usage: bash infra/cleanup_local.sh [--deep]"
  exit 1
elif [[ $# -eq 1 ]]; then
  if [[ "${1}" == "--deep" ]]; then
    DEEP_CLEAN="true"
  else
    echo "ERROR: Unknown option '${1}'. Usage: bash infra/cleanup_local.sh [--deep]"
    exit 1
  fi
fi

REPO_ROOT="$(pwd)"
if [[ "${REPO_ROOT}" == "/" ]] || [[ "${REPO_ROOT}" == "${HOME}" ]] || [[ ! -d "infra" ]]; then
  echo "ERROR: Refusing to clean unexpected directory: ${REPO_ROOT}"
  exit 1
fi

echo "[cleanup] Cleaning transient caches and build outputs in ${REPO_ROOT}..."

TRANSIENT_TARGETS=(
  ".pytest_cache"
  ".mypy_cache"
  ".ruff_cache"
  ".coverage"
  "coverage.xml"
  "htmlcov"
  "outputs"
  "wandb"
  "unsloth_compiled_cache"
  "dashboard/dist"
  "dashboard/.wrangler"
  "dashboard/coverage"
  ".wrangler"
  "build"
)

for target in "${TRANSIENT_TARGETS[@]}"; do
  if [[ -e "${target}" ]]; then
    rm -rf "${target}"
    echo "  removed ${target}"
  fi
done

shopt -s nullglob
for egg_dir in ./*.egg-info ./src/*.egg-info; do
  rm -rf "${egg_dir}"
  echo "  removed ${egg_dir#./}"
done
shopt -u nullglob

find . \
  -path './.git' -prune -o \
  -path './.venv' -prune -o \
  -path './node_modules' -prune -o \
  -path './dashboard/node_modules' -prune -o \
  -name 'node_modules' -prune -o \
  -type d -name '__pycache__' -exec rm -rf {} +

find . \
  -path './.git' -prune -o \
  -path './.venv' -prune -o \
  -path './node_modules' -prune -o \
  -path './dashboard/node_modules' -prune -o \
  -name 'node_modules' -prune -o \
  -type f \( -name '*.pyc' -o -name '*.pyo' \) -delete

if [[ "${DEEP_CLEAN}" == "true" ]]; then
  echo "[cleanup] --deep enabled: removing .venv and node_modules environments..."
  for env_dir in ".venv" "node_modules" "dashboard/node_modules"; do
    if [[ -d "${env_dir}" ]]; then
      rm -rf "${env_dir}"
      echo "  removed ${env_dir}"
    fi
  done
fi

echo "[cleanup] Clean complete."
