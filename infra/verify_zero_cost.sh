#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CHECK_DIST="false"
if [[ $# -gt 1 ]]; then
  echo "ERROR: Usage: bash infra/verify_zero_cost.sh [--check-dist]"
  exit 1
elif [[ $# -eq 1 ]]; then
  if [[ "${1}" == "--check-dist" ]]; then
    CHECK_DIST="true"
  else
    echo "ERROR: Unknown option '${1}'. Usage: bash infra/verify_zero_cost.sh [--check-dist]"
    exit 1
  fi
fi

echo "[1/5] Checking repository for forbidden secret files, Wrangler .dev.vars, weight blobs, or >5 MB source files..."
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  CANDIDATE_FILES=$(git ls-files)
else
  CANDIDATE_FILES=$(
    find . \
      -path './.git' -prune -o \
      -path './.venv' -prune -o \
      -path './.mypy_cache' -prune -o \
      -path './.ruff_cache' -prune -o \
      -path './.pytest_cache' -prune -o \
      -path './.wrangler' -prune -o \
      -path './dashboard/.wrangler' -prune -o \
      -path './dashboard/node_modules' -prune -o \
      -path './node_modules' -prune -o \
      -name 'node_modules' -prune -o \
      -name '*.egg-info' -prune -o \
      -name '__pycache__' -prune -o \
      -path './dashboard/dist' -prune -o \
      -path './outputs' -prune -o \
      -path './wandb' -prune -o \
      -path './unsloth_compiled_cache' -prune -o \
      -type f -print | sed 's|^\./||'
  )
fi

FORBIDDEN_MATCHES=$(
  printf '%s\n' "${CANDIDATE_FILES}" | grep -E '((^|/)\.env($|\.)|(^|/)\.dev\.vars|\.pem$|\.key$|\.safetensors$|\.gguf$|\.bin$|\.pt$|\.pth$|credentials.*\.json$|service-account.*\.json$)' || true
)
if [[ -n "${FORBIDDEN_MATCHES}" ]]; then
  echo "ERROR: Forbidden secret, credential, or model weight blob detected:"
  echo "${FORBIDDEN_MATCHES}"
  exit 1
fi

OVERSIZED_SOURCE=""
while IFS= read -r rel_file; do
  [[ -z "${rel_file}" ]] && continue
  if [[ -f "${rel_file}" ]]; then
    FILE_BYTES=$(wc -c < "${rel_file}" | tr -d '[:space:]')
    if (( FILE_BYTES > 5242880 )); then
      OVERSIZED_SOURCE+="${rel_file} (${FILE_BYTES} bytes)"$'\n'
    fi
  fi
done <<< "${CANDIDATE_FILES}"
if [[ -n "${OVERSIZED_SOURCE}" ]]; then
  echo "ERROR: Repository source file exceeds the 5 MB limit:"
  printf '%s' "${OVERSIZED_SOURCE}"
  exit 1
fi

echo "[2/5] Verifying absence of Cloudflare Pages Functions (guarantees 100% unlimited free static tier)..."
if [[ -d "dashboard/functions" ]] || [[ -d "functions" ]]; then
  echo "ERROR: functions/ directory detected! ToolForge must remain pure static on Cloudflare Pages (\$0.00 unlimited requests)."
  exit 1
fi

if [[ "${CHECK_DIST}" == "true" ]] || [[ -f "dashboard/public/_headers" ]]; then
  echo "[3/5] Verifying Cloudflare _headers, _redirects, and external theme-init.js presence & CSP invariants..."
  for f in "dashboard/public/_headers" "dashboard/public/_redirects" "dashboard/public/theme-init.js"; do
    [[ -f "${f}" ]] || { echo "ERROR: Missing required Cloudflare static configuration file: ${f}"; exit 1; }
  done

  awk 'length($0) >= 2000 { print "ERROR: _headers line exceeds <2000 chars limit at line " NR " (" length($0) " chars)"; exit 1 }' dashboard/public/_headers
  grep -q "Content-Security-Policy:" dashboard/public/_headers || { echo "ERROR: Missing Content-Security-Policy: in dashboard/public/_headers"; exit 1; }
  grep -q "script-src 'self'" dashboard/public/_headers || { echo "ERROR: Missing script-src 'self' in dashboard/public/_headers"; exit 1; }
  grep -q "X-Content-Type-Options: nosniff" dashboard/public/_headers || { echo "ERROR: Missing X-Content-Type-Options: nosniff in dashboard/public/_headers"; exit 1; }

  if [[ -f "dashboard/index.html" ]]; then
    PYTHON_BIN=$(command -v python3 || command -v python)
    "${PYTHON_BIN}" - <<'PY'
import sys
from html.parser import HTMLParser
from pathlib import Path


class InlineScriptAuditor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.offending_lines: list[int] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "script":
            attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
            if not attr_map.get("src"):
                self.offending_lines.append(self.getpos()[0])


auditor = InlineScriptAuditor()
auditor.feed(Path("dashboard/index.html").read_text(encoding="utf-8"))
if auditor.offending_lines:
    lines = ", ".join(str(line) for line in auditor.offending_lines)
    print(f"ERROR: Inline <script> without src= found in dashboard/index.html at line(s): {lines}")
    sys.exit(1)
PY
  fi
else
  echo "[3/5] dashboard/public/_headers not created yet (Phase 2 bootstrap mode); pass --check-dist to enforce UI headers."
fi

echo "[4/5] Verifying zero dangerouslySetInnerHTML in React source..."
if [[ -d "dashboard/src" ]]; then
  if grep -rn "dangerouslySetInnerHTML" dashboard/src/; then
    echo "ERROR: dangerouslySetInnerHTML is forbidden for untrusted LLM output rendering."
    exit 1
  fi
fi

if [[ "${CHECK_DIST}" == "true" ]]; then
  echo "[5/5] Auditing dashboard/dist against Cloudflare Free Plan quotas (<20,000 files, <25 MiB/file) & required root assets..."
  if [[ ! -d "dashboard/dist" ]]; then
    echo "ERROR: dashboard/dist directory does not exist (run 'npm --prefix dashboard run build' first)."
    exit 1
  fi

  FILE_COUNT=$(find dashboard/dist -type f | wc -l | tr -d '[:space:]')
  if (( FILE_COUNT <= 0 || FILE_COUNT > 20000 )); then
    echo "ERROR: dashboard/dist file count (${FILE_COUNT}) violates Cloudflare Pages bounds (must be 1..20000)."
    exit 1
  fi

  OVERSIZED_DIST=$(find dashboard/dist -type f -size +25M -print)
  if [[ -n "${OVERSIZED_DIST}" ]]; then
    echo "ERROR: File in dashboard/dist exceeds Cloudflare Pages 25 MiB limit:"
    echo "${OVERSIZED_DIST}"
    exit 1
  fi

  for dist_asset in "dashboard/dist/_headers" "dashboard/dist/_redirects" "dashboard/dist/theme-init.js"; do
    [[ -f "${dist_asset}" ]] || { echo "ERROR: Missing required compiled asset in dist/: ${dist_asset}"; exit 1; }
  done

  echo "dist/ verified: ${FILE_COUNT} static files, all < 25 MiB, \$0.00/month Cloudflare Pages invariants satisfied."
else
  echo "[5/5] Skipping dist/ check (pass --check-dist after npm run build)."
fi
