#!/usr/bin/env bash
# Run in a clean checkout, after building the package.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
revision=2eb68be53dc4587628d855b6e2f66df5c5889a35
if [[ -e manuscript || -L manuscript ]]; then
  echo "Refusing to overwrite an existing manuscript directory." >&2
  exit 1
fi
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
  git fetch --no-tags --depth=1 https://github.com/tkcaccia/faissR.git "$revision"
fi
git archive "$revision" -- manuscript/jss ':(exclude)manuscript/jss/*.py' |
  tar -xf -
test -s manuscript/jss/replication_article.R
