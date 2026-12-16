#!/usr/bin/env python3
"""murmur - local, private voice dictation for Windows.

    python run.py [--debug] [--settings] [--version]

Same as ``python -m murmur``. Settings live in %APPDATA%\\murmur\\config.json
and are easiest to change from the tray icon's "Settings…" window.
"""

import sys

from murmur.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
