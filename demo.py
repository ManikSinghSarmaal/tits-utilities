#!/usr/bin/env python3
"""
demo.py — Full-featured CLI for Reverb-TTS voice cloning.

Basic usage (your defaults baked in):
    python3 demo.py

Custom text:
    python3 demo.py --text "Any sentence you want spoken."

Preset voice (no WAV needed):
    python3 demo.py --preset en_male_narrator_1 --text "Hello from a preset."

Batch mode (multiple texts → multiple files):
    python3 demo.py --text "First line." "Second line." "Third line."

Speed / duration control:
    python3 demo.py --speed 1.3
    python3 demo.py --duration 5.0

Quality boost:
    python3 demo.py --steps 12 --remasking

Multiple takes:
    python3 demo.py --takes 5

Save / reuse voice (skip re-encoding):
    python3 demo.py --save-voice my_voice.npz
    python3 demo.py --load-voice my_voice.npz --text "Reuse the saved voice."

Cross-language:
    python3 demo.py --text "Bonjour, comment allez-vous?" --language fr

List available options:
    python3 demo.py --list-presets
    python3 demo.py --list-languages
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from reverb_tts import LANGUAGES, SamplerConfig, TTS, Voice


# ── Your defaults ────────────────────────────────────────────────────────────
DEFAULT_REFERENCE = "./abhi_test1.wav"
DEFAULT_TRANSCRIPT = (
    "Perspectives range from the view that all mental states exist in conscious and unconscious versions and that unconscious processes"
)

DEFAULT_TEXT = (
    "An anisotropic two-dimensional encoder is an artificial intelligence "
    "model designed to process flat visual data where height and width "
    "have different resolutions, proportions, or levels of importance. "
    "Unlike standard models that treat vertical and horizontal directions "
    "identically using uniform square grids, anisotropic encoders adapt "
    "how they read space to match the specific shape of the data. "
    "Why directional balance matters in visual processing. "
    "Standard vision models assume images are made of even squares. "
    "However, several real-world examples break this rule. "
    "First, text and documents. Cropped lines of text are much wider than "
    "they are tall, so the model needs sharper horizontal detail to "
    "separate letters sitting side by side than it needs vertically. "
    "Second, medical imaging. Cross-sectional body scans often have "
    "uneven spacing or stretched shapes depending on the direction of the "
    "scan. "
    "Third, audio charts and time plots. The horizontal axis tracks time "
    "while the vertical axis tracks sound frequency, meaning moving left "
    "to right represents something completely different from moving up and "
    "down. "
    "Key ways these models work. "
    "To handle uneven shapes without losing important details, these "
    "encoders typically adjust three main features. "
    "First, uneven position tracking. Models divide their spatial memory "
    "unequally between rows and columns to match the shape of the image, "
    "such as dedicating more detail to the horizontal axis for wide lines "
    "of text. "
    "Second, rectangular processing windows. Instead of using even "
    "squares, the model uses rectangular windows to compress one direction "
    "faster than the other. "
    "Third, directional focus. The model learns separate weights for each "
    "direction so it can pay different levels of attention across "
    "horizontal distances compared to vertical ones."
)


DEFAULT_LANGUAGE = "en"
DEFAULT_OUTPUT = "./manik_op2.wav"
# ─────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reverb-TTS: voice-cloning text-to-speech CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── Voice source (pick one) ──────────────────────────────────────────────
    voice_grp = p.add_argument_group("voice source (pick one approach)")
    voice_grp.add_argument(
        "--reference", "-r", type=str, default=DEFAULT_REFERENCE,
        help="Path to the reference WAV/MP3/FLAC recording (3-10 s ideal).",
    )
    voice_grp.add_argument(
        "--transcript", "-t", type=str, default=DEFAULT_TRANSCRIPT,
        help="Exact transcript of the reference recording.",
    )
    voice_grp.add_argument(
        "--ref-language", type=str, default=DEFAULT_LANGUAGE,
        help="Language of the reference recording (default: en).",
    )
    voice_grp.add_argument(
        "--preset", type=str, default=None,
        help="Use a preset voice by name instead of a recording (e.g. en_male_narrator_1).",
    )
    voice_grp.add_argument(
        "--load-voice", type=str, default=None,
        help="Load a previously saved voice from .npz (skips encoding).",
    )
    voice_grp.add_argument(
        "--save-voice", type=str, default=None,
        help="Save the encoded voice to .npz for fast reuse later.",
    )

    # ── Text to speak ────────────────────────────────────────────────────────
    text_grp = p.add_argument_group("text to speak")
    text_grp.add_argument(
        "--text", nargs="+", default=None,
        help="Text(s) to speak. Multiple texts → batch mode (one file each).",
    )
    text_grp.add_argument(
        "--text-file", type=str, default=None,
        help="Read text from a file. One line per output if --batch-lines is set.",
    )
    text_grp.add_argument(
        "--batch-lines", action="store_true",
        help="With --text-file: treat each non-empty line as a separate text.",
    )
    text_grp.add_argument(
        "--language", "-l", type=str, default=DEFAULT_LANGUAGE,
        help="Language of the text to speak (default: en).",
    )
    text_grp.add_argument(
        "--no-prepare", action="store_true",
        help="Skip Verbalis text normalization (use if text is already verbalized).",
    )

    # ── Output ───────────────────────────────────────────────────────────────
    out_grp = p.add_argument_group("output")
    out_grp.add_argument(
        "--output", "-o", type=str, default=DEFAULT_OUTPUT,
        help="Output WAV path. Batch mode appends _000, _001, … before .wav.",
    )
    out_grp.add_argument(
        "--no-trim", action="store_true",
        help="Keep silent edges in the output (default: trimmed).",
    )

    # ── Generation control ───────────────────────────────────────────────────
    gen_grp = p.add_argument_group("generation control")
    gen_grp.add_argument(
        "--seed", "-s", type=int, default=None,
        help="Seed for reproducible takes. None = random each time.",
    )
    gen_grp.add_argument(
        "--takes", type=int, default=1,
        help="Generate N takes with consecutive seeds (seed, seed+1, …).",
    )
    gen_grp.add_argument(
        "--speed", type=float, default=1.0,
        help="Speed factor on estimated length. >1 = faster, <1 = slower.",
    )
    gen_grp.add_argument(
        "--duration", type=float, default=None,
        help="Force exact output duration in seconds (overrides speed & auto-split).",
    )
    gen_grp.add_argument(
        "--pace", choices=["speech", "recording"], default="speech",
        help="How the reference length is counted: 'speech' (no silence) or 'recording' (whole).",
    )

    # ── Sampler settings ─────────────────────────────────────────────────────
    sam_grp = p.add_argument_group("sampler settings (quality tuning)")
    sam_grp.add_argument("--steps", type=int, default=None, help="Main passes (default: 8). More = better but slower.")
    sam_grp.add_argument("--remasking", action="store_true", default=None, help="Enable remasking (default).")
    sam_grp.add_argument("--no-remasking", action="store_true", help="Disable remasking (faster, slightly lower quality).")
    sam_grp.add_argument("--remask-ratio", type=float, default=None, help="Commits withdrawn per new commit (default: 0.25).")
    sam_grp.add_argument("--t-shift", type=float, default=None, help="Schedule warp (default: 0.1). Lower = more uniform.")
    sam_grp.add_argument("--codebook-penalty", type=float, default=None, help="Coarse-before-fine ordering strength (default: 5.0).")
    sam_grp.add_argument("--position-temperature", type=float, default=None, help="Confidence vs noise scale (default: 5.0).")
    sam_grp.add_argument("--polish-bias", type=float, default=None, help="Reference attention in polish passes (default: 1.0).")
    sam_grp.add_argument("--polish-guidance", type=float, default=None, help="Fine codebook guidance weight (default: 0.5).")

    # ── Model loading ────────────────────────────────────────────────────────
    model_grp = p.add_argument_group("model loading")
    model_grp.add_argument(
        "--variant", "-v", choices=["fp32", "fp16", "int8", "int4"], default="int8",
        help="Weight variant: fp32 (1.2 GB), fp16 (594 MB), int8 (307 MB, default), int4 (191 MB).",
    )
    model_grp.add_argument(
        "--device", "-d", type=str, default=None,
        help="Force device: cuda, mps, or cpu. Default: auto-detect.",
    )
    model_grp.add_argument(
        "--dtype", type=str, default=None, choices=["float32", "float16", "bfloat16"],
        help="Force dtype. Default: auto per device.",
    )
    model_grp.add_argument(
        "--model-path", type=str, default=None,
        help="Load from a local folder instead of Hugging Face.",
    )
    model_grp.add_argument(
        "--hf-token", type=str, default=None,
        help="Hugging Face access token (for private repos).",
    )
    model_grp.add_argument(
        "--batch-frames", type=int, default=8192,
        help="Max target frames per batch (default: 8192). Lower saves VRAM.",
    )

    # ── Info commands ────────────────────────────────────────────────────────
    info_grp = p.add_argument_group("info commands")
    info_grp.add_argument("--list-presets", action="store_true", help="List preset voice names and exit.")
    info_grp.add_argument("--list-languages", action="store_true", help="List supported languages and exit.")
    info_grp.add_argument("--info", action="store_true", help="Print model info (device, dtype, sample rate) and exit.")
    info_grp.add_argument("--dry-run", action="store_true", help="Load model and voice, print settings, but skip generation.")

    return p


def resolve_dtype(name: str):
    import torch
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def build_sampler_overrides(args) -> dict:
    """Collect only the sampler flags the user actually set."""
    overrides = {}
    if args.steps is not None:
        overrides["steps"] = args.steps
    if args.no_remasking:
        overrides["remasking"] = False
    elif args.remasking is not None:
        overrides["remasking"] = True
    if args.remask_ratio is not None:
        overrides["remask_ratio"] = args.remask_ratio
    if args.t_shift is not None:
        overrides["t_shift"] = args.t_shift
    if args.codebook_penalty is not None:
        overrides["codebook_penalty"] = args.codebook_penalty
    if args.position_temperature is not None:
        overrides["position_temperature"] = args.position_temperature
    if args.polish_bias is not None:
        overrides["polish_bias"] = args.polish_bias
    if args.polish_guidance is not None:
        overrides["polish_guidance"] = args.polish_guidance
    return overrides


def resolve_texts(args) -> list[str]:
    """Get the list of texts to speak."""
    if args.text_file:
        raw = Path(args.text_file).read_text().strip()
        if args.batch_lines:
            return [line.strip() for line in raw.splitlines() if line.strip()]
        return [raw]
    if args.text:
        return args.text
    return [DEFAULT_TEXT]


def output_paths(base: str, count: int, take: int = 0, takes_total: int = 1) -> list[str]:
    """Generate output file paths for batch / multi-take scenarios."""
    stem = Path(base).stem
    ext = Path(base).suffix or ".wav"
    parent = Path(base).parent

    paths = []
    for i in range(count):
        parts = []
        if count > 1:
            parts.append(f"{i:03d}")
        if takes_total > 1:
            parts.append(f"take{take}")
        suffix = "_".join(parts)
        name = f"{stem}_{suffix}{ext}" if suffix else f"{stem}{ext}"
        paths.append(str(parent / name))
    return paths


def print_banner(args, tts, voice, texts, sampler_overrides):
    """Print a summary of what's about to happen."""
    print("─" * 60)
    print("  Reverb-TTS Generation")
    print("─" * 60)
    print(f"  Device       : {tts.device}")
    print(f"  Variant      : {args.variant}")
    print(f"  Sample rate  : {tts.sample_rate} Hz")
    print(f"  Voice        : {'preset ' + args.preset if args.preset else 'loaded' if args.load_voice else Path(args.reference).name}")
    print(f"  Voice dur    : {voice.duration:.1f} s")
    print(f"  Language     : {args.language} ({LANGUAGES.get(args.language, '?')})")
    print(f"  Texts        : {len(texts)}")
    for i, t in enumerate(texts[:5]):
        label = f"    [{i}]" if len(texts) > 1 else "    "
        preview = t[:80] + "…" if len(t) > 80 else t
        print(f"{label} \"{preview}\"")
    if len(texts) > 5:
        print(f"    … and {len(texts) - 5} more")
    print(f"  Seed         : {args.seed if args.seed is not None else 'random'}")
    print(f"  Takes        : {args.takes}")
    print(f"  Speed        : {args.speed}x")
    if args.duration:
        print(f"  Duration     : {args.duration} s (forced)")
    print(f"  Pace         : {args.pace}")
    print(f"  Trim         : {not args.no_trim}")
    print(f"  Prepare text : {not args.no_prepare}")
    if sampler_overrides:
        print(f"  Sampler mods : {sampler_overrides}")
    print(f"  Output       : {args.output}")
    print("─" * 60)


def main():
    args = build_parser().parse_args()

    # ── Info commands ────────────────────────────────────────────────────────
    if args.list_languages:
        print("Supported languages:")
        for code, name in sorted(LANGUAGES.items()):
            print(f"  {code}  {name}")
        return

    # ── Load model ───────────────────────────────────────────────────────────
    print(f"Loading model (variant={args.variant})…")
    t0 = time.time()
    model_path = args.model_path or "software-mansion/Reverb-TTS"
    tts = TTS.from_pretrained(
        model_path,
        variant=args.variant,
        device=args.device,
        dtype=resolve_dtype(args.dtype) if args.dtype else None,
        token=args.hf_token,
    )
    tts.batch_frames = args.batch_frames
    print(f"Model loaded in {time.time() - t0:.1f} s  (device={tts.device}, rate={tts.sample_rate} Hz)")

    if args.list_presets:
        print("\nPreset voices:")
        for name in tts.preset_voices():
            print(f"  {name}")
        return

    if args.info:
        print(f"\nDevice     : {tts.device}")
        print(f"Sample rate: {tts.sample_rate} Hz")
        print(f"Variant    : {args.variant}")
        print(f"Defaults   : {tts.sampler}")
        return

    # ── Load / create voice ──────────────────────────────────────────────────
    if args.load_voice:
        print(f"Loading saved voice from {args.load_voice}…")
        voice = Voice.load(args.load_voice)
    elif args.preset:
        print(f"Loading preset voice '{args.preset}'…")
        voice = tts.preset_voice(args.preset)
    else:
        ref = args.reference
        if not Path(ref).is_file():
            print(f"ERROR: reference file not found: {ref}", file=sys.stderr)
            sys.exit(1)
        print(f"Encoding reference ({Path(ref).name}, {args.ref_language})…")
        t0 = time.time()
        voice = tts.voice(ref, args.transcript, language=args.ref_language, prepare=not args.no_prepare)
        print(f"Voice encoded in {time.time() - t0:.1f} s  ({voice.duration:.1f} s of audio)")

    if args.save_voice:
        voice.save(args.save_voice)
        print(f"Voice saved to {args.save_voice}")

    # ── Resolve texts ────────────────────────────────────────────────────────
    texts = resolve_texts(args)
    if not texts:
        print("ERROR: no text to speak.", file=sys.stderr)
        sys.exit(1)

    # ── Sampler overrides ────────────────────────────────────────────────────
    sampler_overrides = build_sampler_overrides(args)

    # ── Banner / dry run ─────────────────────────────────────────────────────
    print_banner(args, tts, voice, texts, sampler_overrides)

    if args.dry_run:
        print("\n[dry-run] Skipping generation.")
        return

    # ── Generate ─────────────────────────────────────────────────────────────
    base_seed = args.seed
    for take_idx in range(args.takes):
        seed = (base_seed + take_idx) if base_seed is not None else None
        take_label = f" (take {take_idx + 1}/{args.takes})" if args.takes > 1 else ""

        print(f"\nGenerating{take_label}…")
        t0 = time.time()

        gen_kwargs = dict(
            text=texts if len(texts) > 1 else texts[0],
            voice=voice,
            language=args.language,
            seed=seed,
            speed=args.speed,
            pace=args.pace,
            prepare=not args.no_prepare,
            trim=not args.no_trim,
            **sampler_overrides,
        )
        if args.duration is not None:
            gen_kwargs["duration"] = args.duration

        result = tts.generate(**gen_kwargs)
        elapsed = time.time() - t0

        # Normalize to list
        audios = result if isinstance(result, list) else [result]
        total_seconds = sum(len(a) / tts.sample_rate for a in audios)
        rtf = total_seconds / elapsed if elapsed > 0 else float("inf")
        print(f"Generated {total_seconds:.1f} s of audio in {elapsed:.1f} s  ({rtf:.1f}× real time)")

        # Write output files
        paths = output_paths(args.output, len(audios), take_idx, args.takes)
        for audio, path in zip(audios, paths):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(path, audio, tts.sample_rate)
            dur = len(audio) / tts.sample_rate
            print(f"  ✓ {path}  ({dur:.1f} s)")

    print("\nDone.")


if __name__ == "__main__":
    main()
