# Chatterbox Local TTS

A local, open-source text-to-speech pipeline for generating voiceover audio from a script file.

## Model

Uses [Chatterbox](https://github.com/resemble-ai/chatterbox) (Resemble AI) — MIT licensed, supports voice cloning from a short reference clip.

Considered and passed on:
- **Kokoro-82M** — no voice cloning, presets only
- **XTTS v2** (Coqui) — CPML license, non-commercial

## Setup

Runs on Mac (Apple Silicon via MPS) and Windows (CPU, or CUDA if an NVIDIA GPU is present) — device is auto-detected.

### macOS

```bash
# Install Homebrew if you don't already have it (check first: brew --version)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python 3.11 specifically — not the newest version, for dependency compatibility
brew install python@3.11
python3.11 --version   # should print Python 3.11.x

# Clone the project
git clone https://github.com/ru-ng/chatterbox-local-tts.git Chatterbox
cd Chatterbox
mkdir voice_samples     # reference voice clips go here
mkdir scripts            # your script files go here (gitignored)

# Create an isolated Python environment for this project
python3.11 -m venv chatterbox-env
source chatterbox-env/bin/activate   # activates it — prompt should show (chatterbox-env)
                                       # must be re-run every time you open a new terminal

# Install required packages
pip install setuptools      # fixes a known PerthImplicitWatermarker "NoneType" bug
pip install chatterbox-tts  # the TTS library itself
pip install peft            # silences a diffusers deprecation warning, optional but recommended

# Optional — only needed if your voice samples are .mp3/.m4a instead of .wav
brew install ffmpeg
```

### Windows

```bat
:: Install Python 3.11 manually from python.org
:: IMPORTANT: tick "Add python.exe to PATH" during install, or python won't be found later
:: Download from: https://www.python.org/downloads/

python --version   :: should print Python 3.11.x

:: Clone the project
git clone https://github.com/ru-ng/chatterbox-local-tts.git Chatterbox
cd Chatterbox
mkdir voice_samples    :: reference voice clips go here
mkdir scripts           :: your script files go here (gitignored)

:: Create an isolated Python environment for this project
python -m venv chatterbox-env
chatterbox-env\Scripts\activate.bat   :: activates it — prompt should show (chatterbox-env)
                                        :: must be re-run every time you open a new Command Prompt

:: Install required packages
pip install setuptools      :: fixes a known "NoneType not callable" watermarker error
pip install chatterbox-tts  :: the TTS library itself
pip install peft            :: clears a deprecation warning, optional but recommended

:: Optional — only needed if voice samples are .mp3/.m4a instead of .wav
:: No one-line installer on Windows — download manually from https://ffmpeg.org/download.html
:: then add the ffmpeg\bin folder to your system PATH
```

Alternative: if you have [Chocolatey](https://chocolatey.org/) and admin rights, `choco install python311 ffmpeg -y` installs Python and ffmpeg (with PATH set up automatically) in one step, skipping the manual python.org download and the ffmpeg PATH step above.

### Manual steps (both platforms, not terminal commands)

1. Copy voice reference clips into `Chatterbox/voice_samples/`
2. Create your script file (e.g. `script.txt`) in `Chatterbox/scripts/`

The first run downloads model weights (~a few GB), one-time only.

### Running tests

Covers the script-parsing and path-validation logic (not the TTS generation itself):

```bash
pip install pytest
pytest test_generate_audio.py
```

### Returning to the project later

Every time you come back in a new terminal window, re-activate the venv before running anything.

**macOS:**
```bash
cd ~/Chatterbox
source chatterbox-env/bin/activate   # prompt should show (chatterbox-env)
```

**Windows:**
```bat
cd Chatterbox
chatterbox-env\Scripts\activate.bat
```

## Usage

```bash
python generate_audio.py scripts/script.txt
```

Defaults to `scripts/script.txt` if no argument is given. Keep your script files under `scripts/` (gitignored — see below).

### Script file format

```
OUTPUT: filename.wav

VOICES:
SpeakerName = voice_samples/reference_clip.mp3

SCRIPT:
SpeakerName: line of dialogue
SpeakerName [tag]: line of dialogue with an emotion tag
```

Speaker tags support:
- **Named emotion tags**: `[excited]`, `[calm]`, `[neutral]`, `[dramatic]`, `[serious]`, `[playful]`
- **Raw parameter overrides**: `[exaggeration=1.0, cfg_weight=0.6]`
- **Both, mixed**: raw overrides win on conflict with a named preset

The `OUTPUT:` line also takes an optional mode flag controlling what gets saved:
- `OUTPUT: filename.wav` — stitched file only (default)
- `OUTPUT: filename.wav [individual]` — one `line{N}_{speaker}.wav` per line, no stitched file
- `OUTPUT: filename.wav [stitched]` — same as the default, stitched file only
- `OUTPUT: filename.wav [individual, stitched]` or `[both]` — both

Re-running with the same `OUTPUT:` filename silently overwrites the existing file — this is intentional, not a bug, so re-generating a line doesn't leave stale versions lying around.

Default generation params: `exaggeration=0.7, cfg_weight=0.8, temperature=0.5, repetition_penalty=1.5` (repetition penalty raised from Chatterbox's default ~1.2 to fix an observed phrase-repeating glitch).

The script validates that the script file exists, every voice file referenced in `VOICES:` exists on disk, and every speaker used in `SCRIPT:` has a matching `VOICES:` entry — it fails fast with a clear error before loading the model.

## Known quirks

- Very short lines (single words) can produce garbled audio — pad into full sentences instead (e.g. `"In a serious tone."` rather than `"Serious."`).
- Occasional phrase repetition is mitigated by `repetition_penalty=1.5`.
- MP3/M4A reference clips work but load slower than `.wav`; clone quality difference is minimal in practice.

## License

MIT — see [LICENSE](LICENSE).
