"""Test package bootstrap.

Adds the ``src/`` layout directory to ``sys.path`` so the tests can import
``agent_message_sanitize`` without an editable install. This lets the suite
run with the standard library only:

    python3 -m unittest discover -s tests
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
