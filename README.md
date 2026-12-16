# speakkkk

Local, private voice dictation for Windows. Press a hotkey, speak, and the text
lands in whatever has focus: VS Code and its AI chats, terminals, browsers, Slack,
anything. Speech recognition runs on your machine with
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Nothing leaves it.

## Features

- **Global hotkey**: toggle (press to start, press to stop) or push-to-talk (hold to talk).
- **Esc cancels** a dictation in progress. Esc is only intercepted while you are recording.
- **Floating status pill**: shows a live level meter while you speak, then a short
  confirmation. It never takes focus.
- **Text cleanup**: removes filler words, understands spoken punctuation and
  "new line", applies your custom replacements, and capitalizes sentences.
- **Custom vocabulary**: names and jargon you add are used to bias recognition.
- **Clipboard-safe paste**: your clipboard is restored afterwards and the transcript
  stays out of Win+V history. A "type" mode that sends keystrokes is available too.
- **History**: every dictation is saved locally. Search it, copy from it, or
  re-paste it from the tray.
- **Settings window**: change everything live, with no restart.
- **GPU support**: uses CUDA automatically when available and falls back to CPU.
- **Start with Windows**, a single instance, and log files for troubleshooting.

## Quick start

Requires Windows 10/11 and Python 3.10 or newer.

```powershell
pip install -r requirements.txt
python run.py
```

Or install it as a package:

```powershell
pip install .
speakkkk          # with a console window (shows the log)
speakkkkw         # without a console
```

The first launch downloads the default model (`tiny.en`, about 75 MB). The pill
shows "Loading model…" while that happens. You can start talking straight away:
the recording is transcribed as soon as the model is ready.

Then click into any text field, press **Ctrl+Alt+Space**, speak, and press it again.

### Desktop icon and start at login

```powershell
python -m speakkkk --install --hotkey "page down+right"
```

This puts a **speakkkk** icon on your desktop (it starts speakkkk and opens the
settings window, or just opens the window if speakkkk is already running), starts
speakkkk quietly in the tray when you sign in, and optionally sets the hotkey.
`python -m speakkkk --uninstall` removes the icon and the login entry.

Hotkeys can be any modifier combo (`ctrl+alt+space`) or two plain keys held
together (`page down+right`: hold PgDn, tap →). The key that completes the combo
is swallowed, so it never types or moves the cursor in your app.

### Command line

| Flag | What it does |
|---|---|
| `--settings` | Open the settings window on start |
| `--install` | Desktop icon + start at login (add `--hotkey KEYS` to set the hotkey) |
| `--uninstall` | Remove the desktop icon and start at login |
| `--hotkey KEYS` | Set the hotkey, e.g. `"page down+right"` |
| `--debug` | Verbose logging |
| `--version` | Print the version |

Launching speakkkk again while it is running opens the settings window of the
running copy.

## Using it

| Action | Toggle mode | Push-to-talk mode |
|---|---|---|
| Start | Press the hotkey | Hold the hotkey |
| Finish | Press the hotkey again | Release any key of the hotkey |
| Cancel | Esc | Esc |

You can press the hotkey again while the previous utterance is still being
transcribed. The new recording starts right away, and results are typed in order.

### Tray menu

Left-click the tray icon to start or stop dictation. Right-click it for:

- the current status
- **Recent**: your last five dictations. Click one to paste it again (or copy it if
  pasting isn't possible).
- **Copy last transcript**
- **Mode** (Toggle or Push-to-talk), **Model**, and **Microphone**
- **Settings…** and **History…**
- **Start with Windows**
- **Quit**

### Settings window

Open it with **Settings…** in the tray menu. Every change applies immediately:

- **Input**: hotkey, mode, microphone, and maximum recording length
- **Engine**: model, device (auto, CPU or CUDA), compute type, language, and CPU threads
- **Text**: vocabulary, replacements, filler removal, voice commands, auto-capitalization,
  and the trailing space
- **Output**: paste or type, and whether to restore the clipboard
- **Feedback**: sounds, the overlay, its position, and the theme (dark, light or system)
- **System**: history size and start with Windows

Hotkeys are written like `ctrl+alt+space`, `ctrl+shift+d`, `windows+alt+h` or `f9`.
A single letter or a lone modifier is rejected because it would get in the way of
normal typing. Esc is reserved for cancelling.

## Voice commands

These are on by default. Turn them off with "Voice commands" in Settings.

| Say | Get |
|---|---|
| "new line" / "newline" | line break |
| "new paragraph" | blank line |
| "period" / "full stop" | `.` |
| "comma" | `,` |
| "question mark" | `?` |
| "exclamation mark" / "exclamation point" | `!` |
| "colon" / "semicolon" | `:` / `;` |
| "open paren" / "close paren" | `(` / `)` |
| "open quote" / "close quote" | quotation marks |
| "em dash" | ` — ` |
| "scratch that" | deletes the current sentence |

Commands are deliberately conservative. "A new line of shoes", "the trial period"
and "in a coma" are left as you said them.

## Models

| Model | Download | Best for |
|---|---|---|
| `tiny.en` (default) | 75 MB | Fastest; fine on any CPU |
| `base.en` | 145 MB | Fast, noticeably more accurate |
| `small.en` | 485 MB | Great accuracy; fast CPU or any GPU |
| `medium.en` | 1.5 GB | Best English accuracy; GPU recommended |
| `distil-large-v3` | 1.5 GB | Close to large quality, fast on a GPU |
| `large-v3-turbo` | 1.6 GB | Multilingual, best on a GPU |

`.en` models are English only. For other languages, use `large-v3-turbo` and set the
language (or `auto`) in Settings.

**GPU**: with the device set to `auto`, speakkkk uses an NVIDIA GPU when CUDA
(cuBLAS and cuDNN for CUDA 12) is installed, with `float16`. Otherwise it uses the
CPU with `int8`. If loading on the GPU fails, it falls back to the CPU and logs why.

Switching models from the tray or Settings loads the new one in the background.
The current model keeps working until the new one is ready.

## Files

Everything lives in `%APPDATA%\speakkkk` (Settings has a button that opens it):

| File | Contents |
|---|---|
| `config.json` | Your settings. Safe to edit by hand while speakkkk is closed. |
| `history.jsonl` | Dictation history, one JSON object per line |
| `speakkkk.log` | Log, rotated at 1 MB (three old copies are kept) |
| `cache\` | Generated sounds and the settings window's browser profile |

Models are downloaded to the standard Hugging Face cache
(`%USERPROFILE%\.cache\huggingface\hub`, or wherever `HF_HOME` points), so they're
shared with other faster-whisper tools.

Set `SPEAKKKK_HOME` to use a different folder. `SPEAKKKK_HOTKEY` and
`SPEAKKKK_MODEL` still override the config at startup for backwards compatibility.

## Privacy

- Audio is processed in memory on your machine and never written to disk.
- The only network access is the one-time model download from Hugging Face.
- History stays in `history.jsonl`. Set history size to 0 in Settings to keep none.
- The log records timings and errors. It only includes the text you dictated when
  you run with `--debug`.

## Troubleshooting

**Nothing happens when I press the hotkey.** Another app may own that shortcut. Pick
a different one in Settings. Apps running as administrator don't receive input from
non-elevated apps, so run speakkkk as administrator if you need to dictate into them.

**"No speech detected".** Check the microphone in the tray's Microphone menu. Watch
the level meter in the pill while you talk. If it barely moves, raise the input level
in Windows sound settings.

**The text doesn't appear.** Make sure a text field has focus when you finish
speaking. Some apps block simulated paste: switch Output to "type" in Settings. If
typing fails, speakkkk copies the text to the clipboard and tells you.

**The first transcription is slow.** The model is still loading or warming up. Later
ones are faster. Larger models on a CPU are slow: try `base.en`, or use a GPU.

**CUDA errors.** Set the device to `cpu` in Settings, or install the CUDA 12 runtime
libraries. Details are in `speakkkk.log`.

**Something else.** Run `python run.py --debug` and look at the console or
`%APPDATA%\speakkkk\speakkkk.log`.

## Architecture

```
run.py, speakkkk/__main__.py   entry: args, DPI awareness, logging, single instance
speakkkk/
  app.py              orchestrator: state machine, worker queue, tray, live config
  hotkeys.py          global hotkey (toggle and hold), Esc to cancel, validation
  config.py           settings dataclass and a thread-safe store with change events
  recorder.py         microphone capture (sounddevice), level meter, max length
  transcriber.py      faster-whisper wrapper, CUDA/CPU selection
  postprocess.py      fillers, voice commands, replacements, capitalization
  injector.py         paste (clipboard-safe) or type, through Win32 SendInput
  history.py          JSONL history
  overlay.py          floating status pill
  icons.py, theme.py  tray icons and design tokens
  sounds.py           short synthesized chimes
  autostart.py        start with Windows (HKCU Run key)
  single_instance.py  named mutex, and a signal that opens settings in the running copy
  logging_setup.py    rotating log file and console
  ui/                 settings and history window
```

The app's state goes `loading → idle ⇄ recording → transcribing → idle`. One worker
thread loads models and transcribes, strictly in order. The hotkey thread never
does heavy work. Starting and stopping are atomic, so a fast double-press can't
transcribe the same recording twice.

### Development

```powershell
pip install -e .[dev]
python -m pytest
```

The tests need no microphone, GPU or network.
