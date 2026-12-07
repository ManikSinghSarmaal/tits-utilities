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

DEFAULT_TEXT = ("I read design.md, engineering.md, the three PRDs, the extension, and the code each note touches, and I checked the trail complaint against the trails stored in ~/.filum/threads. I changed nothing.\n\nThe nine notes reduce to four things: a sort bug (5), a mismatch in how the home models the work (1, 2), the extension becoming Filum's presence in the browser (3, 4, 8, 9), and reachability (6, 7).\n\nThe home, and adding a task while following (1, 2)\n\nI read \"its not the counter-intuitive to me\" as \"it is not intuitive to me\". The line opens by ordering research and implementation, which you only order for something that is not working.\n\nTwo concrete causes are in the code:\n\n\"Step\" means two things. Panels 1 and 2 use it for the workflow, but the Follow panel rewrites its label to Step index + 1 (app.js line 1852), counting the task you are on. You arrive at the third knot and the label under it says \"Step 1\".\nThe third step has four names. It is \"Follow\" on the knot, \"Untangle it\" on the button that leads there, \"The clear thread\" as the heading, and \"Follow the thread\" in the README. design.md wants learning one step to teach all three.\n\nThe deeper cause is that the stepper draws a one-way pipeline, while real use is a loop: you live in Follow and gathering recurs. Note 2 is the same complaint from the inside. handleAddTask is bound only to the Gather form (app.js line 685), and walking back through setStep cancels an open edit and retrospect (app.js line 975). Meanwhile the extension popup can create a task from any website, so Filum gathers from everywhere except its own main view.\n\nWhat I would build is a loose end on the Follow thread:\n\nA faint open ring sits at the far end of the drawn line. A click or a key opens a one-line field in place, Enter ties a knot, and focus never leaves the current task.\nThe knot lands at the end, because Gather's rule is no ordering. A modifier places it right after the current knot for the subtask case.\nThe line's sway already scales with the share of open tasks, so the thread visibly tightens when a knot is added, with no new feedback code.\nThe step names get unified, and the task constructor is factored out. It exists twice today (app.js line 937, extension/background.js line 250) and a third copy would drift.\n\nWeb trails (3)\n\nDuplicates. The cause is page identity. samePage (extension/shared.js line 30) treats two addresses as one page only if they match after removing the fragment.\n\nIn your stored trails, one has 10 nodes that are all the same Google search, another has 18 of 19, another 9 of 9. The only parameter that differs is a token called mstk, which changes while the results page sits open.\nA second pattern is two queries alternating A, B, A, B, A. The back/forward truncation never catches it, because SPA address updates are recorded with no qualifiers (background.js line 98).\n\nThe fix is one canonical identity function: engine plus query for searches, origin plus path plus the query minus volatile parameters for everything else. It is used in two places:\n\nAt capture, repeats fold into one node that keeps a visit count and first and last time.\nAt render, the same fold runs as a lens over stored nodes, so existing trails shorten without rewriting any file.\n\n\"Thread hovers.\" I read this as: a task's trails should lie as several strands along one shared trajectory instead of stacked lists, and hovering is what reveals a strand. At rest each strand is a thin muted line with dots and one label. On hover it turns ink and its titles fade in while the others recede. Runs of pages on one site fold into a single dot that opens the same way. \"Not a complicated knot\" means strands run alongside each other and never cross. The alternative reading is that strands are branches inside one trail (tabs opened from the same page); the drawing would be the same, only the data differs.\n\nPasting a link. I take \"in a chat\" to mean a task's notes editor, since Filum has no chat. When a URL is pasted there, Filum asks the extension whether that page is open in a tab, attaches that tab's trail to the task, and the tab can then be closed without losing how you got there.\n\nThe extension already knows every tab's addresses from memory.chains, so matching needs no new permission. It does need the identity function above.\nThe page reaches the extension through externally_connectable, limited to Filum's own origin.\nThis crosses the drift-log line \"nothing leaves the browser until Capture is pressed\". The defensible boundary is that only the pasted URL's trail is taken, with a quiet \"Trail kept, 4 steps\" and the existing undo.\nIf you meant a real chat app, the hook moves to copy time in the browser. That is a different and more invasive design.\n\nGathering from open tabs (4)\n\nA new user's tangle already exists as their open tabs, so this is Gather performed on the browser, not AI inventing tasks. That distinction matters because engineering.md lists \"AI-generated task suggestions\" as out of scope.\n\nStructure first. The strongest clustering signal is not semantic. The extension already records which tabs descend from the same search, and Chrome knows your tab groups and windows. A lineage cluster comes with its title already: the search query.\nThe model does the last part only. It names clusters and merges near-duplicates. That is small enough for Chrome's on-device model, so tab titles never leave the machine. I have not checked that the on-device model is available on your Chrome and hardware.\nWithout a model, the feature still works with plainer titles.\nThe result is a proposal that lands in Gather, unordered and editable. The empty Gather card shows the offer only when the thread is empty and the extension is connected.\n\nCatalogue order (5)\n\nThis is a bug against your own spec. circumspection.js line 1463 sorts ascending by updatedAt, while PRD v1.0 section 12.3 says \"most recently meaningfully updated first\" and line 199 of the same file already sorts descending. Swapping the comparator's operands fixes it.\n\nA name, and the phone (6, 7)\n\nYou wrote 4371 and the port is 4317, which makes your point for you.\n\nThe name. filum.local over plain http has a trap: it is not a secure context. The service worker will not register and crypto.randomUUID, which app.js uses for every id, does not exist there.\n\nhttp://filum.localhost:4317 avoids this. Chrome resolves any localhost subdomain to loopback with no setup and treats it as secure.\nWhat removes the remembering is not the hostname. It is an \"Open Filum\" link in the extension popup and installing the PWA to the Dock.\nA real filum.local for other devices is the mDNS route you used on the ESP32. It needs HTTPS for the same reason.\nThe extension only accepts loopback hostnames today (shared.js line 123), so it must learn the new name.\n\nAn exposure to fix first. server.listen(PORT) (server.js line 1410) passes no host, so the server listens on every interface with no check of the Host header. Anyone on the same Wi-Fi can read and write threads and the diary. A website can also reach it by DNS rebinding, which the CORS rule does not stop. Binding to loopback plus a Host allowlist closes both and is the same code the naming work touches.\n\nThe phone. I read \"filum.cloud\" as \"my thread on my phone\", with \"context management\" meaning the phone opens where the laptop left off.\n\nMerge model before transport. Saves are whole-file, last write wins. Across two devices that loses edits under any transport, so sync needs a per-task merge by id and updatedAt, plus tombstones for removed tasks.\nSplit view state from content. currentStep and focusIndex live inside the thread file, so opening a thread on the phone would move the laptop's step. They should be per-device, and focus should be a task id, not an index.\nTransport. I would start with the laptop as the only server, reached from the phone over a private network that provides HTTPS, such as Tailscale. That needs no accounts and breaks no rule. An end-to-end encrypted relay at filum.cloud can replace the transport later without touching the merge. It contradicts \"no accounts, no cloud\" in letter, so it is your call and a drift-log entry.\n\nReading aloud and the side pad (8, 9)\n\nI treat these as one surface with two exits.\n\nThe pad (9). Chrome's side panel gives a view beside the page in the same tab, opened from the extension. It holds text only in its own DOM. Copy writes the clipboard, clears the field and closes the panel; nothing is stored, sent, or kept in an undo history.\n\nThe clutter you describe is created when the clipboard flattens a selection across blocks. The extension already reads the selection from the page (extractPageContext), so it can walk the selected blocks and keep real paragraph boundaries, and the clutter never forms. Plain paste still works, with rule-based cleanup.\n\nReading aloud (8). The same cleaned text gets a second exit, Listen.\n\nReverb stays its own Python process with the model loaded, on a loopback port, returning audio in sentence batches the way read_manik.py already writes parts.\nFilum's server stays zero-dependency and at most proxies the request.\nThe panel plays the audio, since an MV3 service worker cannot.\nI do not know Reverb's realtime factor on MPS. That number decides between streaming as it generates and preparing first, so I would measure it before designing further.\n\nTwo extensions of this, if you want them: a reading queue as a thread, each article a knot that Follow plays one at a time, and Circumspection reading a leaf back in your own voice.\n\nOrder\n\n1. Catalogue sort.\n2. Page identity for trails, which also unlocks strands, paste matching and tab clustering.\n3. The loose end and the step names.\n4. Server binding and filum.localhost.\n5. The side panel pad, then Listen on top of it.\n6. Tab gathering.\n7. Merge and sync.\n\nNotes 3 (paste capture), 4, 7, 8 and 9 each need a drift-log entry stating the boundary.\n\nInsight:\nThe trail fold can be a lens because Filum already works that way: completed tasks are masked by visibleTasks() and leaf breaks are never stored. Deriving the short trail from the full one fixes old data for free.\nThe secure-context rule is why localhost works by accident. Any other plain-http name disables the service worker and crypto.randomUUID at once, which would look like \"adding a task does nothing\"."
 )


DEFAULT_LANGUAGE = "en"
DEFAULT_OUTPUT = "./fable_high_try1manik.wav"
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
