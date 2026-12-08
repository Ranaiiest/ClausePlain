from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# A real LANGSMITH_API_KEY in .env must not wrap mocked clients or upload test runs.
os.environ["LANGSMITH_TRACING"] = "false"
