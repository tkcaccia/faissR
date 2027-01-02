#!/usr/bin/env bash

set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 /path/to/HPC-mirror-root" >&2
  echo "Choose a local mirror root. Existing extra files are preserved." >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TARGET_ROOT="$1"
TARGET_SUITE="${TARGET_ROOT}/benchmark_scripts/jss_reproduction"
SOURCE_CAMPAIGN="${SCRIPT_DIR}/final_campaign"
TARGET_CAMPAIGN="${TARGET_SUITE}/final_campaign"

if ! command -v rsync >/dev/null 2>&1; then
  echo "rsync is required to synchronize the publication suite." >&2
  exit 2
fi
if [[ ! -f "${SOURCE_CAMPAIGN}/submit_campaign.R" ]]; then
  echo "Source campaign is incomplete: submit_campaign.R is missing." >&2
  exit 2
fi

# Compare the exact path and digest of every launcher. The old recovery
# scripts belong to the historical source ledger, not this manifest.
export LC_ALL=C
scratch="$(mktemp -d "${TMPDIR:-/tmp}/faissr-sync.XXXXXXXX")"
trap 'rm -f "$scratch/expected" "$scratch/observed"; rmdir "$scratch"' EXIT
awk -F'"' '
  NR == 1 { if ($0 != "\"launcher\",\"md5\",\"sha256\"") exit 2; next }
  NF != 7 || $2 !~ /[.]sh$/ || length($6) != 64 { exit 2 }
  { print $6 "  ./" $2 }
  END { if (NR < 2) exit 2 }
' "$SOURCE_CAMPAIGN/launcher_manifest.csv" | sort > "$scratch/expected"

verify_launchers() {
  if [[ -n "$(find "$1" -name '*.sh' ! -type f -print)" ]]; then
    echo "Expected only regular launcher files in $1." >&2
    exit 2
  fi
  (cd "$1" && find . -type f -name '*.sh' -exec shasum -a 256 {} +) |
    sort > "$scratch/observed"
  if ! diff -u "$scratch/expected" "$scratch/observed"; then
    echo "Launchers differ from the manifest in $1. Inspect missing, extra or changed files." >&2
    exit 2
  fi
}

verify_launchers "$SOURCE_CAMPAIGN"
mkdir -p "${TARGET_SUITE}"
rsync -a --checksum "${SCRIPT_DIR}/" "${TARGET_SUITE}/"
verify_launchers "$TARGET_CAMPAIGN"

source_submitter_sha="$(shasum -a 256 "${SOURCE_CAMPAIGN}/submit_campaign.R" | awk '{print $1}')"
target_submitter_sha="$(shasum -a 256 "${TARGET_CAMPAIGN}/submit_campaign.R" | awk '{print $1}')"
if [[ "${source_submitter_sha}" != "${target_submitter_sha}" ]]; then
  echo "submit_campaign.R checksum differs after synchronization." >&2
  exit 2
fi

find "${TARGET_CAMPAIGN}" -type f -name '*.sh' -print0 |
  xargs -0 -n1 bash -n

echo "Publication suite synchronized successfully."
echo "Target: ${TARGET_SUITE}"
echo "Launchers: $(awk 'END { print NR }' "$scratch/expected")"
echo "submit_campaign.R SHA-256: ${target_submitter_sha}"
