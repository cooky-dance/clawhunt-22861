#!/usr/bin/env bash
# Reference solution: installs the patched modules and the regression tests.
# solution/patch.diff shows the same change as a reviewable diff.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/files"
APP_DIR="${APP_DIR:-/app}"

cp -r "$SRC/." "$APP_DIR/"
