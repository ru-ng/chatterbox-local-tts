from chatterbox.tts import ChatterboxTTS
import torchaudio
import torch
import sys
import os
import re

DEFAULT_PARAMS = {
    "exaggeration": 0.7,
    "cfg_weight": 0.8,
    "temperature": 0.5,
    "repetition_penalty": 1.5,  # higher
}

# Named emotion presets — friendly tags the crew can use instead of raw parameters.
# Tune these values as you test — they're a starting point.
EMOTION_PRESETS = {
    "excited":  {"exaggeration": 0.9, "temperature": 0.7},
    "calm":     {"exaggeration": 0.4, "temperature": 0.5},
    "neutral":  {"exaggeration": 0.5, "temperature": 0.6},
    "dramatic": {"exaggeration": 1.2, "temperature": 0.8},
    "serious":  {"exaggeration": 0.4, "cfg_weight": 0.9, "temperature": 0.5},
    "playful":  {"exaggeration": 0.9, "cfg_weight": 0.6, "temperature": 0.7},
}

def detect_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def parse_speaker_tag(raw_speaker):
    """
    Parses speaker tags, supporting named emotion tags and/or raw parameter overrides:
      'Sarah'                              -> ('Sarah', {})
      'Sarah [excited]'                    -> ('Sarah', {exaggeration: 0.9, temperature: 0.7})
      'Sarah [exaggeration=1.0]'           -> ('Sarah', {exaggeration: 1.0})
      'Sarah [excited, cfg_weight=0.6]'    -> named preset + raw override merged
        (raw overrides win if they conflict with a named preset's values)
    """
    match = re.match(r"^(.*?)\s*\[(.*)\]\s*$", raw_speaker)
    if not match:
        return raw_speaker.strip(), {}

    name = match.group(1).strip()
    overrides = {}

    for item in match.group(2).split(","):
        item = item.strip()
        if not item:
            continue

        if "=" in item:
            # Raw parameter override, e.g. exaggeration=1.0
            key, value = item.split("=", 1)
            overrides[key.strip()] = float(value.strip())
        else:
            # Named emotion tag, e.g. excited
            tag = item.lower()
            if tag in EMOTION_PRESETS:
                overrides.update(EMOTION_PRESETS[tag])
            else:
                print(f"WARNING: unknown tag '[{item}]' — known tags are: {', '.join(EMOTION_PRESETS.keys())}")

    return name, overrides

def parse_script(path):
    voices = {}
    lines = []
    output_name = "conversation.wav"
    mode = None

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.upper() == "VOICES:":
                mode = "voices"
                continue
            if line.upper() == "SCRIPT:":
                mode = "script"
                continue
            if line.upper().startswith("OUTPUT:"):
                output_name = line.split(":", 1)[1].strip()
                if not output_name.lower().endswith(".wav"):
                    output_name += ".wav"
                continue

            if mode == "voices":
                name, path_ = line.split("=", 1)
                voices[name.strip()] = path_.strip()
            elif mode == "script":
                raw_speaker, text = line.split(":", 1)
                speaker, overrides = parse_speaker_tag(raw_speaker)
                lines.append((speaker, text.strip(), overrides))

    return voices, lines, output_name

def validate_voices(voices):
    """Check every voice file referenced actually exists. Fail fast with a clear message."""
    missing = [(name, path) for name, path in voices.items() if not os.path.isfile(path)]
    if missing:
        print("ERROR: the following voice file(s) could not be found:")
        for name, path in missing:
            print(f"  - {name} -> '{path}'")
        print("\nCheck the VOICES: section of your script for typos, and make sure the")
        print("audio files are in the same folder as the script (or use a full path).")
        sys.exit(1)

def main():
    script_path = sys.argv[1] if len(sys.argv) > 1 else "scripts/script.txt"

    if not os.path.isfile(script_path):
        print(f"ERROR: script file not found: '{script_path}'")
        print("Make sure script.txt is in the scripts/ folder,")
        print("or pass the correct file name/path when running it.")
        sys.exit(1)

    voices, lines, output_name = parse_script(script_path)

    print(f"Loaded {len(voices)} voice(s) and {len(lines)} line(s) from {script_path}")
    print(f"Output will be saved as: {output_name}")

    validate_voices(voices)

    # Also check every speaker used in the script has a matching voice
    missing_speakers = {speaker for speaker, _, _ in lines if speaker not in voices}
    if missing_speakers:
        print(f"ERROR: these speaker(s) are used in SCRIPT: but have no entry in VOICES:")
        for s in missing_speakers:
            print(f"  - {s}")
        sys.exit(1)

    device = detect_device()
    print(f"Loading Chatterbox model on {device}...")
    model = ChatterboxTTS.from_pretrained(device=device)

    generated = []
    pause = torch.zeros(1, int(model.sr * 0.4))

    for i, (speaker, text, overrides) in enumerate(lines, start=1):
        params = {**DEFAULT_PARAMS, **overrides}
        override_note = f" (overrides: {overrides})" if overrides else ""
        print(f"[{i}/{len(lines)}] Generating {speaker}: {text[:50]}...{override_note}")

        wav = model.generate(
            text=text,
            audio_prompt_path=voices[speaker],
            exaggeration=params["exaggeration"],
            cfg_weight=params["cfg_weight"],
            temperature=params["temperature"],
            repetition_penalty=params["repetition_penalty"],
        )

        # Individual line files
        # filename = f"line{i}_{speaker}.wav"
        # torchaudio.save(filename, wav, model.sr)
        # print(f"  Saved {filename}")

        generated.append(wav)

    if generated:
        print(f"Stitching into {output_name}...")
        pieces = []
        for i, wav in enumerate(generated):
            pieces.append(wav)
            if i < len(generated) - 1:
                pieces.append(pause)
        conversation = torch.cat(pieces, dim=1)
        torchaudio.save(output_name, conversation, model.sr)
        print(f"Done! Saved as {output_name}")
    else:
        print("No lines generated.")

if __name__ == "__main__":
    main()
