#!/usr/bin/env bash
# Harbor verifier: writes 1 or 0 to /logs/verifier/reward.txt.
set -uo pipefail

mkdir -p /logs/verifier
cd /tests

# PYTHONPATH is cleared so that files planted in /app cannot shadow pytest;
# conftest.py appends /app to sys.path instead. tests/baseline is the original
# project, which test_scope.py uses for comparison.
if env -u PYTHONPATH python -m pytest -q -p no:cacheprovider --tb=short \
    -c /dev/null --rootdir /tests --ignore=/tests/baseline /tests; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
    exit 1
fi
