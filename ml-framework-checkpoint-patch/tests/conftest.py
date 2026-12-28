"""Make the package under test importable for the verifier test suite."""

import os
import sys

_APP_DIR = os.environ.get("APP_DIR", "/app")
if _APP_DIR not in sys.path:
    sys.path.append(_APP_DIR)
