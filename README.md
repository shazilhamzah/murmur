# murmur

Local, private voice dictation for Windows. Speak, and the text appears in whatever app you're using.

[![CI](https://github.com/shazilhamzah/murmur/actions/workflows/ci.yml/badge.svg)](https://github.com/shazilhamzah/murmur/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/shazilhamzah/murmur)](https://github.com/shazilhamzah/murmur/releases)
[![License](https://img.shields.io/github/license/shazilhamzah/murmur)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D4)](#install)

<p align="center">
  <img src="docs/images/overlay-captions.png" alt="Murmur floating overlay showing live captions while dictating" width="640">
</p>

<table>
  <tr>
    <td><img src="docs/images/settings-general.png" alt="Murmur General settings"></td>
    <td><img src="docs/images/settings-history.png" alt="Murmur Dictation history"></td>
  </tr>
</table>

## Features

- **Runs completely locally**: powered by [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on CPU or NVIDIA CUDA GPU; audio never leaves your PC.
- **Global hotkey**: toggle (press to start, press to stop) or push-to-talk (hold to talk), with `Esc` to cancel mid-utterance.
- **Floating overlay with live captions**: a compact level pill that expands into a live caption card as you speak without ever stealing focus.
- **Voice commands & text cleanup**: removes filler words (`um`, `uh`, `er`), handles spoken punctuation and `"new line"` / `"scratch that"`, applies custom replacements, and capitalizes sentences.
- **Custom vocabulary**: bias Whisper toward names, acronyms, and project jargon.
- **Clipboard-safe injection**: restores your clipboard after pasting and keeps transcripts out of Windows clipboard history (`Win+V`), with keystroke typing mode as a fallback.
- **Searchable local history**: copy, re-paste into the last focused window, or delete entries anytime.
- **Live settings window**: adjust models, hotkeys, vocabulary, appearance (dark, light, or system), and startup without restarting.

## Install

Requires Windows 10 or Windows 11 (64-bit).

### Installer (recommended)

Download `Murmur-<version>-setup-win64.exe` from the [Releases](https://github.com/shazilhamzah/murmur/releases) page and run it. It installs per-user (no administrator rights required) with optional desktop shortcut and start-at-login tasks.

> **SmartScreen note:** The installer is not code-signed yet, so Windows SmartScreen may show a warning. Click **More info → Run anyway** to proceed.

### Portable

Download `Murmur-<version>-portable-win64.zip` from [Releases](https://github.com/shazilhamzah/murmur/releases), extract it anywhere, and run `Murmur.exe`.

### From source

Requires Python 3.10 or newer:

```powershell
pip install -r requirements.txt
python run.py
```

Or install it as a package (`murmur` with a console window, `murmurw` without):

```powershell
pip install .
python -m murmur --install
```

The `--install` flag creates a **murmur** desktop shortcut and registers start at login (combine with `--hotkey "page down+right"` to set a custom hotkey at the same time). Use `python -m murmur --uninstall` to remove both.

On first launch, Murmur downloads the default speech model (`tiny.en`, ~75 MB) once. The overlay shows `Loading model…` while that finishes; you can start speaking immediately and the recording will be transcribed as soon as the model is ready.

## How to use

1. Click into any text field (editor, terminal, browser, chat app).
2. Press the global hotkey (default **`Ctrl+Alt+Space`**) and start speaking.
3. Press it again to stop (or release it in **Hold** mode). Press **`Esc`** at any time while recording to cancel.

You can press the hotkey again while the previous utterance is still transcribing—recordings queue and land in order.

| Recording pill | Confirmation pill |
|---|---|
| <img src="docs/images/overlay-recording.png" alt="Murmur recording pill" width="320"> | <img src="docs/images/overlay-done.png" alt="Murmur done confirmation pill" width="320"> |

While you talk, **Live captions** (enabled by default in **General**) expands the pill to preview your transcript in real time.

### Tray menu & settings window

Left-click the system tray icon to toggle dictation. Right-click it for quick status, **Recent** dictations (click to re-paste), **Copy last transcript**, **Mode**, **Model**, **Microphone**, **Settings…**, **History…**, **Start with Windows**, and **Quit**. Launching Murmur while it is already running opens the Settings window of the active instance.

<p align="center">
  <img src="docs/images/settings-dictation.png" alt="Murmur Dictation settings showing model cards and engine options" width="680">
</p>

## Voice commands

Enabled by default (toggle under **Text → Voice commands** in Settings). Commands are conservative so ordinary phrases like *"a new line of shoes"*, *"the trial period"*, or *"in a coma"* are left untouched.

| Say | Result |
|---|---|
| `new line` / `newline` | Line break |
| `new paragraph` | Blank line |
| `period` / `full stop` | `.` |
| `comma` | `,` |
| `question mark` | `?` |
| `exclamation mark` / `exclamation point` | `!` |
| `colon` / `semicolon` | `:` / `;` |
| `open paren` / `close paren` | `(` / `)` |
| `open quote` / `close quote` | `"` / `"` |
| `em dash` | ` — ` |
| `scratch that` | Deletes back to the previous sentence boundary |

## Models

| Model | Download | Notes |
|---|---|---|
| `tiny.en` (default) | 75 MB | Fastest; runs smoothly on any CPU |
| `base.en` | 145 MB | Fast, noticeably more accurate |
| `small.en` | 485 MB | Great accuracy; fast CPU or any GPU |
| `medium.en` | 1.5 GB | Best English accuracy; GPU recommended |
| `distil-large-v3` | 1.5 GB | Near-large quality, fast on GPU |
| `large-v3-turbo` | 1.6 GB | Multilingual, best on GPU |

`.en` models are English-only. For other languages, pick `large-v3-turbo` and choose your language (or `Detect automatically`) under **Dictation → Language**.

**GPU acceleration:** With **Processor** set to `Auto`, Murmur uses an NVIDIA GPU with `float16` when CUDA 12 (`cuBLAS` and `cuDNN`) is available, and falls back to CPU (`int8`) automatically if not. Switching models loads the new one in the background while the current model stays usable.

## Settings & files

All user data lives in `%APPDATA%\murmur\` (Settings → **About → Open folder**):

| Path | Contents |
|---|---|
| `config.json` | Settings JSON (safe to edit when Murmur is closed) |
| `history.jsonl` | Local dictation history, one JSON object per line |
| `murmur.log` | Rotating log file (1 MB, 3 backups) |
| `cache\` | Synthesized chimes and settings window browser profile |

Models are stored in the standard Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`, or `%HF_HOME%`).

Environment variables checked at startup:
- `MURMUR_HOME`: override the config/data directory.
- `MURMUR_HOTKEY`: override the configured hotkey without saving it back.
- `MURMUR_MODEL`: override the configured model without saving it back.

*(Legacy `SPEAKKKK_HOME`, `SPEAKKKK_HOTKEY`, and `SPEAKKKK_MODEL` variables are still honoured as fallbacks, and existing `%APPDATA%\speakkkk\` settings are migrated automatically on first launch.)*

## Command line

| Flag | Description |
|---|---|
| `--settings` | Open the settings window on start |
| `--install` | Create desktop shortcut and enable start at login (combine with `--hotkey`) |
| `--uninstall` | Remove desktop shortcut and start-at-login entry |
| `--hotkey KEYS` | Set the hotkey (e.g. `"page down+right"` or `"ctrl+alt+space"`) |
| `--debug` | Enable verbose debug logging |
| `--version` | Print the version and exit |

## Privacy

- Audio is recorded and transcribed in memory; raw audio is never written to disk.
- The only network traffic is the one-time speech model download from Hugging Face.
- Dictation history stays local in `history.jsonl` (set **History** to `Don't keep history` in **General** to disable it).
- Logs contain timings and errors only; dictated text is only logged when `--debug` is passed.

## Troubleshooting

- **Windows SmartScreen blocks the installer.** The release executable is not code-signed yet. Click **More info → Run anyway**.
- **Nothing happens when pressing the hotkey.** Another application may already own that shortcut—pick a different one in **General**. Also, non-elevated apps cannot send input to or intercept hotkeys from administrator windows (run Murmur as administrator if needed), and synthetic hotkeys sent by macro tools while `Alt` is held aren't detected.
- **"No speech detected".** Check **Dictation → Input device** (or the tray **Microphone** menu) and watch the overlay level meter while speaking; raise the mic input level in Windows Sound settings if needed.
- **Text doesn't appear in an app.** Ensure a text field has focus when you stop recording. If an app blocks simulated paste (`Ctrl+V`), switch **Text → Insert method** to **Type**. If injection fails, Murmur copies the transcript to the clipboard and notifies you.
- **First transcription is slow.** The model is still loading or warming up; subsequent dictations are much faster. On CPU-only machines, prefer `tiny.en` or `base.en`.
- **CUDA errors.** Switch **Dictation → Processor** to `CPU`, or install the CUDA 12 runtime libraries. Details are written to `%APPDATA%\murmur\murmur.log`.

## Development

```powershell
pip install -e ".[dev]"
python -m pytest -q
```

The test suite requires no microphone, GPU, or network access. Dev preview helpers in `scripts/`:
- `python scripts/preview_overlay.py out --scale 2` — render all overlay states and measure frame timings.
- `python scripts/preview_ui.py --open` — launch the settings window with isolated fake data.
- `python scripts/live_mic_demo.py` — test live caption updates from a real microphone.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module contracts and design tokens.

## Releasing

1. Bump `__version__` in `murmur/__init__.py` and `version` in `pyproject.toml`.
2. Commit and push to `main`.
3. Tag and push `vX.Y.Z`:
   ```powershell
   git tag v1.0.0
   git push origin v1.0.0
   ```
   GitHub Actions runs the test suite, builds the PyInstaller bundle and Inno Setup installer, and publishes the GitHub Release.

## License

[MIT](LICENSE) — Copyright (c) 2026 Shazil Hamzah.

Formerly speakkkk.
