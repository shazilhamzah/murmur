#!/usr/bin/env python3
"""speakkkk - local, private voice dictation for Windows.

    python run.py [--debug] [--settings] [--version]

Same as ``python -m speakkkk``. Settings live in %APPDATA%\\speakkkk\\config.json
and are easiest to change from the tray icon's "Settings…" window.
"""

import sys

from speakkkk.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
