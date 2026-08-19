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

def stitch(generated, pause):
    """Concatenate generated line waveforms with a pause between each."""
    pieces = []
    for i, wav in enumerate(generated):
        pieces.append(wav)
        if i < len(generated) - 1:
            pieces.append(pause)
    return torch.cat(pieces, dim=1)

def detect_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def validate_path_within_project(name, context):
    """Reject absolute paths or '..' traversal that would escape the project folder."""
    normalized = os.path.normpath(name)
    if os.path.isabs(name) or normalized == os.pardir or normalized.startswith(os.pardir + os.sep):
        print(f"ERROR: {context} '{name}' resolves outside the project folder, which isn't allowed.")
        sys.exit(1)

def validate_plain_name(name, context):
    """Reject path separators entirely — for names that should never be a path."""
    if "/" in name or "\\" in name:
        print(f"ERROR: {context} '{name}' contains a path separator, which isn't allowed.")
        sys.exit(1)

def parse_speaker_tag(raw_speaker, line_num):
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
            key = key.strip()
            try:
                overrides[key] = float(value.strip())
            except ValueError:
                print(f"ERROR: line {line_num}: invalid value for '{key}' — '{value.strip()}' is not a number")
                sys.exit(1)
        else:
            # Named emotion tag, e.g. excited
            tag = item.lower()
            if tag in EMOTION_PRESETS:
                overrides.update(EMOTION_PRESETS[tag])
            else:
                print(f"WARNING: line {line_num}: unknown tag '[{item}]' — known tags are: {', '.join(EMOTION_PRESETS.keys())}")

    return name, overrides

def parse_output_line(raw_output):
    """
    Parses the OUTPUT: line, supporting an optional mode flag:
      'filename.wav'                       -> ('filename.wav', {'stitched'})
      'filename.wav [individual]'          -> ('filename.wav', {'individual'})
      'filename.wav [stitched]'            -> ('filename.wav', {'stitched'})
      'filename.wav [individual, stitched]'
      'filename.wav [both]'                -> ('filename.wav', {'individual', 'stitched'})
    Defaults to stitched-only if no flag is given.
    """
    match = re.match(r"^(.*?)\s*\[(.*)\]\s*$", raw_output)
    if not match:
        name, modes = raw_output.strip(), {"stitched"}
    else:
        name = match.group(1).strip()
        modes = set()
        for item in match.group(2).split(","):
            item = item.strip().lower()
            if not item:
                continue
            if item == "both":
                modes.update({"individual", "stitched"})
            elif item in ("individual", "stitched"):
                modes.add(item)
            else:
                print(f"WARNING: unknown OUTPUT flag '[{item}]' — known flags are: individual, stitched, both")
        if not modes:
            modes = {"stitched"}

    if not name.lower().endswith(".wav"):
        name += ".wav"

    validate_path_within_project(name, "OUTPUT filename")

    return name, modes

def parse_script(path):
    voices = {}
    lines = []
    output_name = "conversation.wav"
    output_modes = {"stitched"}
    mode = None

    with open(path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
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
                output_name, output_modes = parse_output_line(line.split(":", 1)[1].strip())
                continue

            if mode == "voices":
                if "=" not in line:
                    print(f"ERROR: malformed VOICES line {line_num}: '{line}'")
                    print("Expected format: SpeakerName = path/to/voice_sample.wav")
                    sys.exit(1)
                name, path_ = line.split("=", 1)
                voices[name.strip()] = path_.strip()
            elif mode == "script":
                if ":" not in line:
                    print(f"ERROR: malformed SCRIPT line {line_num}: '{line}'")
                    print("Expected format: SpeakerName: line of dialogue")
                    sys.exit(1)
                raw_speaker, text = line.split(":", 1)
                speaker, overrides = parse_speaker_tag(raw_speaker, line_num)
                validate_plain_name(speaker, f"speaker name on line {line_num}")
                lines.append((speaker, text.strip(), overrides))

    return voices, lines, output_name, output_modes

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

    voices, lines, output_name, output_modes = parse_script(script_path)

    print(f"Loaded {len(voices)} voice(s) and {len(lines)} line(s) from {script_path}")
    print(f"Output mode(s): {', '.join(sorted(output_modes))}")
    if "stitched" in output_modes:
        print(f"Stitched output will be saved as: {output_name}")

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

    try:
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

            if "individual" in output_modes:
                filename = f"line{i}_{speaker}.wav"
                torchaudio.save(filename, wav, model.sr)
                print(f"  Saved {filename}")

            generated.append(wav)
    except Exception as e:
        print(f"ERROR: generation failed on line {i} ({speaker}): {e}")
        if "stitched" in output_modes and generated:
            dirname, basename = os.path.split(output_name)
            partial_name = os.path.join(dirname, f"partial_{basename}")
            print(f"Saving partial stitched output ({len(generated)}/{len(lines)} line(s)) as {partial_name}...")
            torchaudio.save(partial_name, stitch(generated, pause), model.sr)
        sys.exit(1)

    if not generated:
        print("No lines generated.")
    elif "stitched" in output_modes:
        print(f"Stitching into {output_name}...")
        torchaudio.save(output_name, stitch(generated, pause), model.sr)
        print(f"Done! Saved as {output_name}")
    else:
        print("Done! (individual files only, no stitched output)")

if __name__ == "__main__":
    main()
