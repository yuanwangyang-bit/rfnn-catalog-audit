"""Entry point: ``python -m rfnn.server`` launches the editor.

Defaults to http://127.0.0.1:8000; override with --host / --port. The
real CLI logic lives in :mod:`scripts.launch_gui` so users can also
discover it from the scripts folder; this module just defers to it.
"""

from __future__ import annotations

from rfnn.server._launcher import main

if __name__ == "__main__":
    main()
