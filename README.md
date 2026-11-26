# Reverb-TTS — Workflow Guide

> Zero-shot voice-cloning TTS in 7 languages (en, de, fr, es, it, pl, pt).
> 297 M parameters · 24 kHz output · runs on CUDA, Apple MPS, or CPU.

---

## 1 · Installation with `uv` (recommended)

[`uv`](https://docs.astral.sh/uv/) is a fast Python package manager that replaces pip + venv + pip-tools. One `uv sync` resolves everything from `pyproject.toml` and locks it.

### First-time setup

```bash
# 1. Install uv (if you don't have it already)
curl -LsSf https://astral.sh/uv/install.sh | sh
# or on Mac:
brew install uv

# 2. Clone the repo
git clone https://github.com/software-mansion-labs/Reverb-TTS.git
cd Reverb-TTS

# 3. Sync — creates .venv, installs everything from pyproject.toml, locks versions
uv sync
```

That's it. `uv sync` reads `pyproject.toml`, creates a `.venv` in the project, resolves all dependencies (torch, torchaudio, transformers ≥ 5.3, verbalis, etc.), writes `uv.lock`, and installs the `reverb-tts` package in editable mode — all in one command.

### Running scripts

```bash
# Option A: use 'uv run' — it auto-activates the project venv
uv run python3 demo.py --text "Hello world"

# Option B: activate the venv yourself
source .venv/bin/activate
python3 demo.py --text "Hello world"
```

`uv run` is the cleanest way — you never have to remember to activate anything.

### Updating after a git pull

```bash
cd Reverb-TTS
uv sync          # re-resolves if pyproject.toml changed, no-ops if nothing did
```

### Why uv instead of pip + venv

| Pain point with pip | How uv fixes it |
|---|---|
| Packages pile up system-wide in `/Library/Frameworks/Python.framework/…` and conflict across projects | `uv sync` installs into a per-project `.venv` automatically — nothing touches your system Python |
| You forget to `pip freeze > requirements.txt` and lose reproducibility | `uv.lock` is generated automatically with exact hashes; commit it |
| Creating a venv + activating + pip install is 3 manual steps | `uv sync` does all three in one command |
| Re-installing the same packages in every project venv wastes disk | uv uses a **global package cache** (`~/.cache/uv/`) — each venv just symlinks into the cache, so the actual bytes live in one place |
| `pip install -e .` sometimes breaks editable installs | `uv sync` handles editable installs natively from `pyproject.toml` |

### How uv avoids redundant disk usage

uv maintains a **global cache** at `~/.cache/uv/` (Mac: `~/Library/Caches/uv/`). When multiple projects need the same version of `torch` or `transformers`, the wheel is downloaded and unpacked once. Each project's `.venv` hardlinks or symlinks to the cached copy. So:

- **10 projects using torch 2.14.1** → stored once on disk (~800 MB), not 10 times
- `uv cache clean` reclaims unused cache space
- `uv cache prune` removes only entries no project currently references

```bash
# Check cache disk usage
uv cache dir         # where the cache lives
du -sh "$(uv cache dir)"

# Clean up unreferenced packages
uv cache prune
```

---

## 2 · Alternative: plain pip + venv (if you can't use uv)

```bash
git clone https://github.com/software-mansion-labs/Reverb-TTS.git
cd Reverb-TTS

python3 -m venv .venv
source .venv/bin/activate

pip install -e .
```

The `pyproject.toml` already declares every dependency, so `pip install -e .` pulls them all. The key requirement is `transformers>=5.3` — many system Pythons ship 4.x, which will fail with `ImportError: cannot import name 'Qwen3Config'`.

---

## 3 · Core Concepts

| Term | What it is |
|---|---|
| `TTS` | The loaded model — holds the network, codec, tokenizer |
| `Voice` | A cloned voice — encoded reference audio + its transcript |
| `SamplerConfig` | Controls how the model samples audio (quality vs. speed trade-off) |
| `variant` | Weight precision: `fp32`, `fp16`, `int8` (default), `int4` |
| `language` | 2-letter code: `en` `de` `fr` `es` `it` `pl` `pt` |

---

## 4 · Quickstart

```python
import soundfile as sf
from reverb_tts import TTS

# Load model (downloads ~307 MB int8 weights on first run)
tts = TTS.from_pretrained()

# Create a cloned voice from a 3–10 s recording + exact transcript
voice = tts.voice(
    "reference.wav",
    "The exact words spoken in the recording, verbatim.",
    language="en",
)

# Generate speech
audio = tts.generate("Hello! This is my cloned voice.", voice, language="en")

# Save result
sf.write("output.wav", audio, tts.sample_rate)   # 24 000 Hz
```

---

## 5 · Command Reference

### 5.1 `TTS.from_pretrained` — Load the model

```python
tts = TTS.from_pretrained(
    name_or_path = "software-mansion/Reverb-TTS",  # HF repo or local folder
    variant       = "int8",    # "fp32" | "fp16" | "int8" | "int4"
    revision      = "v1.0.0",  # HF revision / tag (None = latest)
    token         = None,      # HF access token if repo is private
    device        = None,      # "cuda" | "mps" | "cpu" — auto-picks if None
    dtype         = None,      # torch dtype — auto-picks per device if None
    sampler       = None,      # SamplerConfig — override defaults globally
    codec         = "eustlb/higgs-audio-v2-tokenizer",  # keep default
    codec_revision= None,
)
```

| Flag | Choices | Default | Effect |
|---|---|---|---|
| `variant` | `fp32` `fp16` `int8` `int4` | `int8` | Download size (1.2 GB / 594 MB / **307 MB** / 191 MB). All run at the same speed after load. |
| `device` | `cuda` `mps` `cpu` | auto | Force a specific device. |
| `dtype` | any `torch.dtype` | auto | `bfloat16` on CUDA with bf16, `float16` on MPS, `float32` on CPU. |
| `sampler` | `SamplerConfig(...)` | defaults | Pre-set global sampler options (see §5.4). |

**Common patterns:**

```python
# Fastest download, MPS on Apple Silicon
tts = TTS.from_pretrained(variant="int4", device="mps")

# CPU-only run, full precision
import torch
tts = TTS.from_pretrained(device="cpu", dtype=torch.float32)

# Local weights folder (after manual download)
tts = TTS.from_pretrained("/path/to/local/weights")
```

---

### 5.2 `tts.voice` — Create a voice from a recording

```python
voice = tts.voice(
    audio        = "reference.wav",  # file path OR numpy/torch array
    text         = "Exact transcript of the recording.",
    language     = "en",
    sample_rate  = None,   # required when audio is an array; ignored for files
    prepare      = True,   # run Verbalis text normalizer (numbers → words etc.)
)
```

| Param | Type | Notes |
|---|---|---|
| `audio` | `str` / `Path` / `np.ndarray` / `torch.Tensor` | Any sample rate; any format (WAV, MP3, FLAC…). Accepts mono or stereo. |
| `text` | `str` | The *exact* words in the recording. Accuracy is critical for quality. |
| `language` | `str` | 2-letter code for the **recording's** language. |
| `prepare` | `bool` | Set `False` only if text is already verbalized ("forty-nine dollars" not "\$49"). |

**Voice persistence** — save/load to avoid re-encoding:

```python
voice.save("anna.npz")          # write codec codes to disk
voice = Voice.load("anna.npz")  # reload — no WAV needed
```

**Preset voices** (no recording required):

```python
tts.preset_voices()                        # list all presets
# → ['de_female_standard', 'en_male_narrator_1', 'pl_male_standard', …]

voice = tts.preset_voice("en_male_narrator_1")
```

---

### 5.3 `tts.generate` — Synthesize speech

```python
audio = tts.generate(
    text      = "Text to speak.",   # str OR list[str]
    voice     = voice,              # Voice OR list[Voice]
    language  = "en",               # str OR list[str]

    # --- optional flags ---
    seed      = None,    # int: reproducible take; None draws random
    speed     = 1.0,     # float: >1 = faster, <1 = slower
    duration  = None,    # float (seconds): override length estimate entirely
    pace      = "speech",# "speech" | "recording" (how reference length is counted)
    prepare   = True,    # bool: normalize text with Verbalis
    trim      = True,    # bool: cut silent edges from result
    sampler   = None,    # SamplerConfig: one-call overrides
    # any SamplerConfig field can also be passed directly:
    steps     = 8,
    remasking = True,
)
```

Returns `np.ndarray` (float32, 24 kHz) for a single string, or `list[np.ndarray]` for a list.

#### All flags explained

| Flag | Type | Default | What it does |
|---|---|---|---|
| `seed` | `int \| None` | `None` | Same seed → same audio. Useful for reproducible workflows. |
| `speed` | `float` | `1.0` | Multiply / divide the estimated duration. `1.25` = 25 % faster. |
| `duration` | `float \| None` | `None` | Override the auto-estimate with an exact length in seconds. Disables long-text splitting. |
| `pace` | `"speech"` / `"recording"` | `"speech"` | `"speech"` ignores long pauses when setting the pace. `"recording"` counts the entire recording. |
| `prepare` | `bool` | `True` | Pre-process text: numbers, dates, symbols → spoken words. Set `False` for already-normalized text. |
| `trim` | `bool` | `True` | Strip silent edges from the output. Set `False` to keep them. |
| `sampler` | `SamplerConfig \| None` | model default | Provide a `SamplerConfig` instance to override for this call only. |

---

### 5.4 `SamplerConfig` — Quality vs. speed knobs

```python
from reverb_tts import SamplerConfig

config = SamplerConfig(
    steps               = 8,     # main decoding passes (content + timing)
    remasking           = True,  # re-evaluate earlier commits each pass
    remask_ratio        = 0.25,  # fraction of commits re-evaluated
    t_shift             = 0.1,   # schedule warp (few commits early, most late)
    codebook_penalty    = 5.0,   # coarse codebook decided before fine
    position_temperature= 5.0,   # higher = more random positions
    polish_bias         = 1.0,   # attention towards reference in polish passes
    polish_guidance     = 0.5,   # guidance weight for fine codebooks (4-7)
)

# Apply globally at load time:
tts = TTS.from_pretrained(sampler=config)

# Or override for one call:
audio = tts.generate(text, voice, language="en", steps=12, remasking=False)
```

| Setting | Default | Practical effect |
|---|---|---|
| `steps` | 8 | More steps → slower but potentially better. 12 is a good quality boost. |
| `remasking` | True | Disabling is faster; mild WER regression (~0.15 pp). |
| `remask_ratio` | 0.25 | Higher = more revisions per step. |
| `t_shift` | 0.1 | Lower = more uniform schedule; near 1.0 = all at the end. |
| `codebook_penalty` | 5.0 | Increase to enforce coarse → fine ordering more strictly. |
| `position_temperature` | 5.0 | Lower = greedier position selection. |
| `polish_bias` | 1.0 | Higher = more reference-faithful timbre in polish. |
| `polish_guidance` | 0.5 | 1.0 gave similar WER with marginally lower similarity. |

---

## 6 · Workflow Recipes

### Batch synthesis (many texts)

```python
texts  = ["First line.", "Second line.", "Third line."]
audios = tts.generate(texts, voice, language="en", seed=0)

for i, audio in enumerate(audios):
    sf.write(f"line_{i:03d}.wav", audio, tts.sample_rate)
```

### Multi-voice, multi-language batch

```python
anna   = tts.preset_voice("en_female_standard")
pierre = tts.preset_voice("fr_male_standard")

audios = tts.generate(
    ["Hello, how are you?", "Bonjour, comment ça va?"],
    [anna, pierre],
    language=["en", "fr"],
    seed=42,
)
```

### Generate N takes and pick the best

```python
takes = [tts.generate(text, voice, language="en", seed=s) for s in range(5)]
for i, t in enumerate(takes):
    sf.write(f"take_{i}.wav", t, tts.sample_rate)
```

### Speed control

```python
fast  = tts.generate(text, voice, language="en", speed=1.4)    # 40 % faster
slow  = tts.generate(text, voice, language="en", speed=0.75)   # 25 % slower
fixed = tts.generate(text, voice, language="en", duration=5.0) # exactly 5 s
```

### Cross-language voice (same voice, different language)

```python
en_voice = tts.voice("anna.wav", "English transcript.", language="en")
audio_de = tts.generate("Guten Morgen!", en_voice, language="de")
audio_es = tts.generate("¡Buenos días!", en_voice, language="es")
```

### Long text (auto-split)

```python
long_text = """Very long article text here. It goes on for many sentences.
Every sentence can be very detailed. The model will cut it at sentence ends
into ~15 s pieces and join them automatically."""

audio = tts.generate(long_text, voice, language="en", seed=0)
sf.write("long_output.wav", audio, tts.sample_rate)
```

### High-quality preset (more steps)

```python
audio = tts.generate(
    text, voice, language="en",
    steps=12,
    remasking=True,
    seed=0,
)
```

### Save / reuse a voice (avoid re-encoding)

```python
# First time: encode the WAV and save
voice = tts.voice("reference.wav", "My transcript.", language="en")
voice.save("my_voice.npz")

# Every subsequent run: load directly
from reverb_tts import Voice
voice = Voice.load("my_voice.npz")
audio = tts.generate("New text.", voice, language="en")
```

---

## 7 · demo.py CLI Reference

The included `demo.py` wraps the full API as a CLI. All examples use `uv run`.

### Quick examples

```bash
# Default (uses your baked-in reference WAV + transcript)
uv run python3 demo.py

# Custom text
uv run python3 demo.py --text "Any sentence you want."

# Preset voice (no WAV needed)
uv run python3 demo.py --preset en_male_narrator_1 --text "Hello from a preset."

# Batch: multiple texts → multiple files
uv run python3 demo.py --text "Line one." "Line two." "Line three."

# Speed / duration
uv run python3 demo.py --speed 1.3
uv run python3 demo.py --duration 5.0

# Multiple takes
uv run python3 demo.py --takes 5 --seed 0

# High quality
uv run python3 demo.py --steps 12 --remasking

# Cross-language
uv run python3 demo.py --text "Bonjour!" --language fr

# Save voice for reuse
uv run python3 demo.py --save-voice my_voice.npz
uv run python3 demo.py --load-voice my_voice.npz --text "Reuse it."

# Lightweight variant
uv run python3 demo.py --variant int4

# Read from text file, one line = one output
uv run python3 demo.py --text-file lines.txt --batch-lines

# Dry run (load model + voice, print settings, skip generation)
uv run python3 demo.py --dry-run

# List presets / languages
uv run python3 demo.py --list-presets
uv run python3 demo.py --list-languages
```

### Full flag reference

| Flag | Short | Default | Description |
|---|---|---|---|
| `--reference` | `-r` | *(your WAV)* | Reference recording path |
| `--transcript` | `-t` | *(your transcript)* | Exact transcript of the reference |
| `--ref-language` | | `en` | Language of the reference |
| `--preset` | | — | Use a preset voice instead of a recording |
| `--load-voice` | | — | Load a saved `.npz` voice (skip encoding) |
| `--save-voice` | | — | Save the encoded voice to `.npz` |
| `--text` | | *(default text)* | Text(s) to speak (multiple = batch) |
| `--text-file` | | — | Read text from a file |
| `--batch-lines` | | off | Each non-empty line in the file → separate output |
| `--language` | `-l` | `en` | Language of the text to speak |
| `--no-prepare` | | off | Skip Verbalis text normalization |
| `--output` | `-o` | `output.wav` | Output file path |
| `--no-trim` | | off | Keep silent edges |
| `--seed` | `-s` | random | Seed for reproducibility |
| `--takes` | | `1` | Generate N takes (consecutive seeds) |
| `--speed` | | `1.0` | Speed factor (> 1 faster, < 1 slower) |
| `--duration` | | — | Force exact output length in seconds |
| `--pace` | | `speech` | `speech` or `recording` |
| `--steps` | | `8` | Sampler main passes |
| `--remasking` | | on | Enable remasking |
| `--no-remasking` | | — | Disable remasking (faster) |
| `--remask-ratio` | | `0.25` | Commits withdrawn per new commit |
| `--t-shift` | | `0.1` | Schedule warp |
| `--codebook-penalty` | | `5.0` | Coarse-before-fine strength |
| `--position-temperature` | | `5.0` | Confidence vs. noise scale |
| `--polish-bias` | | `1.0` | Reference attention in polish |
| `--polish-guidance` | | `0.5` | Fine codebook guidance |
| `--variant` | `-v` | `int8` | `fp32` / `fp16` / `int8` / `int4` |
| `--device` | `-d` | auto | `cuda` / `mps` / `cpu` |
| `--dtype` | | auto | `float32` / `float16` / `bfloat16` |
| `--model-path` | | HF hub | Local weights folder |
| `--hf-token` | | — | Hugging Face access token |
| `--batch-frames` | | `8192` | Max target frames per batch |
| `--list-presets` | | — | Print preset names and exit |
| `--list-languages` | | — | Print supported languages and exit |
| `--info` | | — | Print model info and exit |
| `--dry-run` | | — | Load everything but skip generation |

---

## 8 · Supported Languages

| Code | Language |
|---|---|
| `en` | English |
| `de` | German |
| `fr` | French |
| `es` | Spanish |
| `it` | Italian |
| `pl` | Polish |
| `pt` | Portuguese |

A voice recorded in one language can speak any of the seven, though it sounds most natural in its own.

---

## 9 · Output Format

- **Sample rate:** 24 000 Hz (access via `tts.sample_rate`)
- **Dtype:** `numpy.float32`
- **Channels:** mono (1-D array)
- **Save with soundfile:** `sf.write("out.wav", audio, tts.sample_rate)`

---

## 10 · Device & Memory Guide

| Hardware | Recommended variant | Recommended dtype |
|---|---|---|
| NVIDIA GPU (≥ 8 GB VRAM) | `int8` or `fp16` | auto (`bfloat16`) |
| Apple M-series (MPS) | `int8` or `int4` | auto (`float16`) |
| CPU (no GPU) | `int4` | `float32` |

```python
import torch
tts = TTS.from_pretrained(device="cpu", dtype=torch.float32, variant="int4")
```

---

## 11 · Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `ImportError: cannot import name 'Qwen3Config'` | `transformers < 5.3` installed | `uv sync` (or `pip install "transformers>=5.3,<6"`) |
| `ModuleNotFoundError: No module named 'torchaudio'` | torchaudio not installed | `uv sync` (or `pip install torchaudio`) |
| `ModuleNotFoundError: No module named 'verbalis'` | verbalis not installed | `uv sync` (or `pip install verbalis`) |
| `RuntimeError: operator torchvision::nms does not exist` | stale torchvision mismatched with new torch | `pip uninstall torchvision` (reverb-tts doesn't need it) |
| Takes sound slow / fast | Reference has long pauses | Use `pace="speech"` (default) or `speed=1.2` |
| Words cut off at the end | End-of-take codec noise trimmed too aggressively | Use `trim=False` |
| Output too quiet | Reference recording was quiet | Record at –20 dBFS or louder |
| Output is only ~0.2 s | Reference far longer than 10 s (e.g. 50 s): the model emits near-silence and `trim` cuts it all | Use a 3–10 s reference with its exact transcript; re-save the voice (`--save-voice`) |
| `huggingface.co` connection errors when offline / sandboxed | Hub is checked on every load | `HF_HUB_OFFLINE=1` once the model is cached |

---

## 12 · Package Management Tips

### Clean up system-level pollution

If you previously ran `pip install` outside a venv (like I did when fixing your deps), those packages now sit in `/Library/Frameworks/Python.framework/…` and may conflict. To clean that up:

```bash
# See what's in the system site-packages
pip3 list --path /Library/Frameworks/Python.framework/Versions/3.10/lib/python3.10/site-packages

# Remove the ones reverb-tts installed system-wide (now that uv manages them)
pip3 uninstall transformers torchaudio verbalis torch safetensors huggingface-hub
```

Once you use `uv sync` inside the project, those system packages are irrelevant — `uv run` only sees the project's `.venv`.

### Best practices

1. **Never `pip install` into the system Python.** Always use `uv sync` inside a project, or `uv pip install` into a venv.
2. **Commit `uv.lock`** so collaborators get identical versions.
3. **One `uv sync` per project** — uv's global cache means the disk cost is near-zero for shared packages.
4. **Use `uv run`** instead of activating venvs — it's shorter and can't forget to deactivate.

---

## 13 · Project Layout

```
Reverb-TTS/
├── .python-version        Python version pin for uv
├── pyproject.toml         Package metadata + all dependencies
├── uv.lock                Locked dependency versions (auto-generated)
├── .venv/                 Project venv (created by uv sync)
├── demo.py                Full-featured CLI (see §7)
├── read_manik.py          PDF → cleaned text → audio in your voice (see §14)
├── CLAUDE.md              Conventions for future Claude Code sessions
├── output_sounds/         Generated PDF audio (git-ignored *.wav)
├── manik.npz              Saved voice (9 s reference clip: manik_ref.wav)
├── main.md                ← this file
├── README.md              Upstream README
├── reverb_tts/
│   ├── tts.py             Public API: TTS, Voice
│   ├── text.py            Text normalization, length estimation, long-text splitting
│   ├── audio.py           Audio loading (any format/rate), silence trimming
│   ├── sampler.py         Masked-diffusion sampler and SamplerConfig
│   └── model.py           Qwen3 backbone + audio embeddings/heads, quantization
├── tests/                 Unit tests (no download needed — uses a tiny random model)
└── docs/
    ├── overview.md        Model design and benchmark results
    ├── usage.md           Official usage guide
    └── reference.md       Safetensors / ExecuTorch variants, repo layout
```

---

## 14 · read_manik.py — listen to a PDF

Reads a PDF and speaks its main text in your saved voice (`manik.npz` by default).

```bash
uv sync --extra pdf                          # once: pypdf (+ psutil for --debug memory stats)
python3 read_manik.py paper.pdf              # → output_sounds/paper_manik.wav
python3 read_manik.py paper.pdf --debug      # verbose log: stage, pid, RAM/CPU/MPS, timings, warnings
python3 read_manik.py paper.pdf --text-only  # preview the cleaned text, no audio, no model
python3 read_manik.py paper.pdf --pages 3-10 --drop-references
python3 read_manik.py paper.pdf --search revenue growth   # only paragraphs mentioning these words
python3 read_manik.py paper.pdf --exclude copyright doi   # drop paragraphs mentioning these words
```

Options: `-o`, `--voice`, `--language`, `--pages`, `--search`, `--exclude`, `--drop-references`, `--text-only`, `--save-text`, `--keep-parts`, `--speed`, `--seed`, `--variant`, `--device`, `--debug`/`-v`, `--heartbeat SEC`.

**Listen while it generates.** Finished sections are saved straight away as
`output_sounds/<name>_manik_parts/<name>_manik_part001.wav`, `…part002.wav`, … (play them in order). When the whole PDF is
done they are merged into `output_sounds/<name>_manik.wav` and the part files are deleted (`--keep-parts` keeps them; Ctrl-C leaves them in place).

**Logging.** Normal mode prints the short progress log. `--debug` adds, on every line, the timestamp, pid, process RSS and the
active stage; start/end of each stage (pdf-extract, text-clean, model-load, generate part N, write part N, merge-parts) with wall
time, CPU time and memory change; a heartbeat every 10 s (stage, RSS, CPU %, threads, free system RAM, MPS memory); per-batch
audio length and speed vs. real time; and Python/library warnings.

**Basic filtering** (plain rules, no AI):

- Page numbers removed: `12`, `Page 3 of 9`, `- 4 -`, roman numerals.
- Running headers/footers removed: short lines that repeat (digits ignored) at the top/bottom of ≥ 40 % of pages (needs ≥ 3 pages).
- URLs, emails and citation markers like `[12]` removed.
- End-of-line hyphenation repaired, wrapped lines joined into paragraphs, ligatures (ﬁ, ﬂ) fixed.
- Crumbs (stray numbers, lone labels, table debris with < 3 words) dropped.
- Text is split into ~350-character pieces at sentence ends, generated in batches, joined with short pauses.

**Tip:** run `--text-only` first; if something unwanted remains, add it to `--exclude`.

### Future plans (not built yet)

- **OCR** for scanned/image-only PDFs (today these just error out with "no text layer").
- **Smarter structure detection**: tables, figure captions, footnotes, sidebars, multi-column reading order, and heading-aware pauses.
- **Intelligent cleanup / summarising** with an LLM: keep only the key information, expand abbreviations, skip boilerplate.
- Chapter/section selection from the PDF outline, resumable long jobs, and per-section audio files.
