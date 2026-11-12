"""
conftest.py
-----------
Shared pytest fixtures and configuration for the Module II test suite.

Ensures the project root is importable so `src.*` imports resolve
regardless of where pytest is invoked from.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
