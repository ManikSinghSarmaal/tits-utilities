#!/usr/bin/env python3
"""
read_manik.py — turn a PDF, text, or Markdown file into an audio file read in your cloned voice (default: manik.npz).

    python3 read_manik.py paper.pdf                  # → output_sounds/paper_manik.wav
    python3 read_manik.py notes.txt                  # → output_sounds/notes_manik.wav
    python3 read_manik.py paper.pdf -o paper.wav --pages 3-10
    python3 read_manik.py paper.pdf --debug          # verbose log: stages, pid, RAM/CPU/MPS, timings
    python3 read_manik.py paper.pdf --search "revenue" "growth"     # only paragraphs mentioning these
    python3 read_manik.py paper.pdf --exclude "copyright" "doi"     # drop paragraphs mentioning these
    python3 read_manik.py paper.pdf --drop-references               # stop at References / Bibliography
    python3 read_manik.py paper.pdf --text-only                     # just print the cleaned text (no model, no audio)

While it runs, finished sections are saved as output_sounds/<name>_manik_parts/<name>_manik_partNNN.wav so you can start
listening at once; when everything is done they are merged into one file and the parts are deleted (--keep-parts keeps them).

This is a basic text-layer parser: it will NOT work on scanned PDFs (no OCR yet, see main.md "Future plans").

Cleaning applied before speaking:
  - page numbers ("12", "Page 3 of 9", "- 4 -", roman numerals) are removed
  - headers/footers repeated across pages are removed
  - URLs, emails and bare citation markers like [12] are removed
  - end-of-line hyphenation is repaired and wrapped lines are joined into paragraphs
"""

import argparse
import contextlib
import gc
import logging
import os
import platform
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

try:
    import psutil
except ImportError:  # optional: richer memory/CPU numbers in --debug
    psutil = None

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_VOICE = SCRIPT_DIR / "manik.npz"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output_sounds"
DEFAULT_LANGUAGE = "en"
OUTPUT_SUFFIX = "_manik"  # <pdf name>_manik.wav
CHUNK_CHARS = 350        # target size of one spoken piece
BATCH = 6                # pieces generated per model call
PAUSE_SENTENCE = 0.25    # seconds of silence between pieces
PAUSE_PARAGRAPH = 0.6    # ... and between paragraphs

# ── Filtering ────────────────────────────────────────────────────────────────

PAGE_NUMBER = re.compile(
    r"""^\s*[-–—\[(]?\s*(?:page|p\.|pg\.?)?\s*(?:\d{1,4}|[ivxlcdm]{1,7})\s*(?:(?:of|/)\s*\d{1,4})?\s*[-–—\])]?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
CITATION = re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]")
REFERENCES_HEADING = re.compile(r"^\s*(?:\d+\.?\s*)?(references|bibliography|works cited)\s*$", re.IGNORECASE)
LIGATURES = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "­": ""}


def _shape(line: str) -> str:
    """A line with its digits blanked, so 'Report 2024 | 3' and 'Report 2024 | 4' compare equal."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages: Sequence[List[str]], edge: int = 2, share: float = 0.4) -> set:
    """Shapes of lines that sit in the top/bottom `edge` lines of at least `share` of the pages (headers/footers)."""
    if len(pages) < 3:
        return set()
    counts: dict = {}
    for lines in pages:
        content = [line for line in lines if line.strip()]
        # Headers/footers are short; a long repeated line is body text.
        seen = {_shape(line) for line in content[:edge] + content[-edge:] if len(line.strip()) <= 90}
        for shape in seen:
            counts[shape] = counts.get(shape, 0) + 1
    need = max(3, int(share * len(pages)))
    return {shape for shape, n in counts.items() if n >= need and shape}


def clean_pages(pages: Sequence[str], drop_references: bool = False) -> List[str]:
    """Raw per-page text in, a list of clean paragraphs out."""
    split = [[line.rstrip() for line in page.replace("\r", "").split("\n")] for page in pages]
    repeated = find_repeated_lines(split)

    paragraphs: List[str] = []
    current: List[str] = []

    def flush() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for lines in split:
        longest = max((len(line) for line in lines), default=0)
        for line in lines:
            for bad, good in LIGATURES.items():
                line = line.replace(bad, good)
            if not line.strip():
                flush()
                continue
            if PAGE_NUMBER.match(line) or _shape(line) in repeated:
                continue
            if drop_references and REFERENCES_HEADING.match(line):
                flush()
                return _finish(paragraphs)
            line = EMAIL.sub("", URL.sub("", CITATION.sub("", line))).strip()
            if not line:
                continue
            # A short line ending a sentence closes the paragraph (ragged-right text), as does a heading-like line.
            if current and current[-1].endswith("-") and line[:1].islower():
                current[-1] = current[-1][:-1] + line      # repair hyphenation across the line break
            else:
                current.append(line)
            if line[-1] in ".!?:" and len(line) < 0.6 * longest:
                flush()
        flush()  # a page break ends a paragraph only when the page ended on a sentence
    return _finish(paragraphs)


def _finish(paragraphs: List[str]) -> List[str]:
    out = []
    for p in paragraphs:
        p = re.sub(r"\s+", " ", p).strip()
        p = re.sub(r"\s+([.,;:!?])", r"\1", p)   # a removed citation/URL leaves a gap before punctuation
        if len(re.findall(r"[A-Za-z]{2,}", p)) >= 3:   # drop crumbs: stray numbers, lone labels, table debris
            out.append(p)
    return out


RULE_OR_DECOR = re.compile(r"^\s*[─—\-=*_★\s]{3,}\s*$")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _clean_plain_line(line: str) -> str:
    """Strips Markdown formatting markers from a single line of plain/Markdown text."""
    line = MD_LINK.sub(r"\1", line)
    line = re.sub(r"^\s*>\s?", "", line)
    line = re.sub(r"^\s*#{1,6}\s+", "", line)
    line = re.sub(r"^\s*[-*+]\s+", "", line)
    line = line.replace("★", "").replace("`", "").replace("**", "").replace("__", "")
    line = re.sub(r"[─—]{2,}", "", line)
    return re.sub(r"\s+", " ", line).strip()


def clean_text_file(raw_text: str, drop_references: bool = False) -> List[str]:
    """Raw .txt/.md text in, a list of clean spoken paragraphs out (keeps short headings)."""
    paragraphs: List[str] = []
    current: List[str] = []

    def flush() -> None:
        if not current:
            return
        text = re.sub(r"\s+", " ", " ".join(current)).strip()
        current.clear()
        if not text:
            return
        if text[-1] not in ".!?:":
            text += "."
        paragraphs.append(text)

    for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw_line.strip()
        if not stripped or RULE_OR_DECOR.match(stripped):
            flush()
            continue
        if drop_references and REFERENCES_HEADING.match(stripped):
            flush()
            return paragraphs
        starts_block = bool(re.match(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+)", stripped))
        if starts_block:
            flush()
        cleaned = _clean_plain_line(stripped)
        if cleaned:
            current.append(cleaned)
        if re.match(r"^#{1,6}\s+", stripped):
            flush()
    flush()
    return paragraphs


def filter_paragraphs(paragraphs: List[str], search: Sequence[str], exclude: Sequence[str]) -> List[str]:
    def hit(p: str, words: Sequence[str]) -> bool:
        low = p.lower()
        return any(re.search(rf"\b{re.escape(w.lower())}\b", low) for w in words)

    if search:
        paragraphs = [p for p in paragraphs if hit(p, search)]
    if exclude:
        paragraphs = [p for p in paragraphs if not hit(p, exclude)]
    return paragraphs


def to_chunks(paragraphs: List[str], limit: int = CHUNK_CHARS) -> List[tuple]:
    """(text, ends_paragraph) pieces of about `limit` characters, cut at sentence ends."""
    chunks: List[tuple] = []
    for p in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", p)
        buf = ""
        for s in sentences:
            if buf and len(buf) + len(s) + 1 > limit:
                chunks.append((buf, False))
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            chunks.append((buf, True))
    return chunks


# ── Logging & resource monitoring ────────────────────────────────────────────

log = logging.getLogger("read_manik")
_stage = ["startup"]  # the part of the program that is running now, shown on every debug line


_process = psutil.Process() if psutil is not None else None  # one object, so cpu_percent has a baseline


def snapshot() -> Dict[str, float]:
    """Memory/CPU of this process (and the GPU allocator when torch is already loaded). Cheap enough to call often."""
    info: Dict[str, float] = {}
    if _process is not None:
        info["rss_mb"] = _process.memory_info().rss / 2**20
        info["cpu_pct"] = _process.cpu_percent(interval=None)  # since the previous call; can exceed 100 (multi-core)
        info["threads"] = _process.num_threads()
        info["sys_avail_mb"] = psutil.virtual_memory().available / 2**20
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info["rss_mb"] = peak / (2**20 if sys.platform == "darwin" else 2**10)  # peak, not current: install psutil
    torch = sys.modules.get("torch")
    if torch is not None and hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            info["mps_mb"] = torch.mps.current_allocated_memory() / 2**20
            info["mps_driver_mb"] = torch.mps.driver_allocated_memory() / 2**20
        except Exception:  # an allocator that is not initialised yet
            pass
    elif torch is not None and torch.cuda.is_available():
        info["cuda_mb"] = torch.cuda.memory_allocated() / 2**20
    return info


def fmt_snapshot(info: Dict[str, float]) -> str:
    labels = {"rss_mb": "rss={:.0f}MB", "sys_avail_mb": "sys_free={:.0f}MB", "cpu_pct": "cpu={:.0f}%",
              "threads": "threads={:.0f}", "mps_mb": "mps={:.0f}MB", "mps_driver_mb": "mps_driver={:.0f}MB",
              "cuda_mb": "cuda={:.0f}MB"}
    return " ".join(labels[k].format(v) for k, v in info.items() if k in labels)


class ContextFilter(logging.Filter):
    """Adds pid, current stage and RSS to every record (used by the debug format)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.pid = os.getpid()
        record.stage = _stage[0]
        # Not snapshot(): its CPU reading is relative to the previous call, and every log line would reset it.
        record.rss = _process.memory_info().rss / 2**20 if _process is not None else 0.0
        return True


def setup_logging(debug: bool) -> None:
    handler = logging.StreamHandler(sys.stdout)
    if debug:
        handler.addFilter(ContextFilter())
        handler.setFormatter(logging.Formatter(
            "%(asctime)s.%(msecs)03d %(levelname)-7s pid=%(pid)d rss=%(rss).0fMB [%(stage)s] "
            "%(name)s.%(funcName)s:%(lineno)d  %(message)s", datefmt="%H:%M:%S"))
    else:
        handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    log.setLevel(logging.DEBUG if debug else logging.INFO)
    logging.getLogger("reverb_tts").setLevel(logging.DEBUG if debug else logging.INFO)
    # Library chatter (HTTP calls, download bars' loggers…) only appears in debug, and then at INFO, never DEBUG.
    for name in ("httpx", "httpx2", "httpcore", "urllib3", "filelock", "huggingface_hub", "transformers", "fsspec"):
        logging.getLogger(name).setLevel(logging.INFO if debug else logging.WARNING)
    logging.captureWarnings(True)  # python warnings become 'py.warnings' log lines
    warnings.simplefilter("default" if debug else "once")


@contextlib.contextmanager
def stage(name: str) -> Iterator[None]:
    """Marks a part of the program: debug logs enter/exit with wall time, CPU time and the memory change."""
    previous, _stage[0] = _stage[0], name
    before, wall, cpu = snapshot(), time.perf_counter(), time.process_time()
    log.debug("▶ start   %s | %s", name, fmt_snapshot(before))
    try:
        yield
    finally:
        after = snapshot()
        log.debug("◀ end     %s | wall=%.2fs cpu=%.2fs rss_delta=%+.0fMB | %s", name, time.perf_counter() - wall,
                  time.process_time() - cpu, after.get("rss_mb", 0) - before.get("rss_mb", 0), fmt_snapshot(after))
        _stage[0] = previous


class Heartbeat(threading.Thread):
    """Debug only: every `interval` seconds, says which stage is active and what it costs."""

    def __init__(self, interval: float):
        super().__init__(daemon=True, name="heartbeat")
        self.interval, self.stop_event, self.started = interval, threading.Event(), time.perf_counter()

    def run(self) -> None:
        while not self.stop_event.wait(self.interval):
            log.debug("♥ heartbeat  stage=%s elapsed=%.0fs | %s", _stage[0], time.perf_counter() - self.started,
                      fmt_snapshot(snapshot()))

    def stop(self) -> None:
        self.stop_event.set()


def log_environment(args: argparse.Namespace) -> None:
    log.debug("pid=%d python=%s platform=%s cpus=%s", os.getpid(), platform.python_version(), platform.platform(),
              os.cpu_count())
    log.debug("psutil=%s", psutil.__version__ if psutil else "missing — install it for live RSS/CPU/threads (only peak RSS is shown)")
    log.debug("env HF_HUB_OFFLINE=%s TMPDIR=%s", os.environ.get("HF_HUB_OFFLINE"), os.environ.get("TMPDIR"))
    log.debug("args: %s", {k: str(v) for k, v in vars(args).items()})


# ── PDF ──────────────────────────────────────────────────────────────────────

def parse_pages(spec: Optional[str], total: int) -> List[int]:
    """'3-10', '2,5,7-9' (1-based) → zero-based page indexes."""
    if not spec:
        return list(range(total))
    out: List[int] = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        out.extend(i - 1 for i in range(lo, hi + 1) if 1 <= i <= total)
    return out


RULE_OR_DECOR = re.compile(r"^\s*[─—\-=*_★\s]{3,}\s*$")
MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _clean_plain_line(line: str) -> str:
    """Strips Markdown formatting markers from a single line of plain/Markdown text."""
    line = MD_LINK.sub(r"\1", line)
    line = re.sub(r"^\s*>\s?", "", line)
    line = re.sub(r"^\s*#{1,6}\s+", "", line)
    line = re.sub(r"^\s*[-*+]\s+", "", line)
    line = line.replace("★", "").replace("`", "").replace("**", "").replace("__", "")
    line = re.sub(r"[─—]{2,}", "", line)
    return re.sub(r"\s+", " ", line).strip()


def clean_text_file(raw_text: str, drop_references: bool = False) -> List[str]:
    """Raw .txt/.md text in, a list of clean spoken paragraphs out (keeps short headings)."""
    paragraphs: List[str] = []
    current: List[str] = []

    def flush() -> None:
        if not current:
            return
        text = re.sub(r"\s+", " ", " ".join(current)).strip()
        current.clear()
        if not text:
            return
        if text[-1] not in ".!?:":
            text += "."
        paragraphs.append(text)

    for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        stripped = raw_line.strip()
        if not stripped or RULE_OR_DECOR.match(stripped):
            flush()
            continue
        if drop_references and REFERENCES_HEADING.match(stripped):
            flush()
            return paragraphs
        starts_block = bool(re.match(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+)", stripped))
        if starts_block:
            flush()
        cleaned = _clean_plain_line(stripped)
        if cleaned:
            current.append(cleaned)
        if re.match(r"^#{1,6}\s+", stripped):
            flush()
    flush()
    return paragraphs


def extract_pages(pdf_path: Path, pages_spec: Optional[str]) -> List[str]:
    try:
        from pypdf import PdfReader
    except ImportError:
        sys.exit("pypdf is missing: run `uv add pypdf` (or `pip install pypdf`).")
    reader = PdfReader(str(pdf_path))
    indexes = parse_pages(pages_spec, len(reader.pages))
    log.debug("pdf has %d page(s); reading %d", len(reader.pages), len(indexes))
    return [reader.pages[i].extract_text() or "" for i in indexes]


# ── Audio output: progressive parts, then one merged file ────────────────────

def write_wav(path: Path, wav, rate: int) -> None:
    """Writes to a temporary name and renames, so a player never opens a half-written file."""
    import soundfile as sf
    tmp = path.with_name(path.name + ".tmp")
    sf.write(str(tmp), wav, rate, format="WAV")
    tmp.replace(path)


def merge_parts(parts: List[Path], out: Path, rate: int) -> float:
    """Streams the parts into one file (never holds the whole audio in memory); returns its length in seconds."""
    import soundfile as sf
    tmp = out.with_name(out.name + ".tmp")
    frames = 0
    with sf.SoundFile(str(tmp), "w", samplerate=rate, channels=1, format="WAV", subtype="FLOAT") as merged:
        for part in parts:
            data, part_rate = sf.read(str(part), dtype="float32")
            if part_rate != rate:
                raise RuntimeError(f"{part.name} has rate {part_rate}, expected {rate}")
            merged.write(data)
            frames += len(data)
    tmp.replace(out)
    return frames / rate


def default_output(source: Path) -> Path:
    return DEFAULT_OUTPUT_DIR / f"{source.stem}{OUTPUT_SUFFIX}.wav"


# ── Main ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Read a PDF, text, or Markdown file aloud in your cloned voice.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("source", type=Path, metavar="FILE", help="PDF, .txt, or .md file to read.")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help=f"Output WAV (default: {DEFAULT_OUTPUT_DIR.name}/<file name>{OUTPUT_SUFFIX}.wav).")
    p.add_argument("--voice", type=Path, default=DEFAULT_VOICE, help=f"Saved voice .npz (default: {DEFAULT_VOICE.name}).")
    p.add_argument("--language", "-l", default=DEFAULT_LANGUAGE, help="Language of the input text (default: en).")
    p.add_argument("--pages", help="Pages to read (PDF only), 1-based, e.g. '3-10' or '1,4,6-8'.")
    p.add_argument("--search", nargs="+", default=[], metavar="WORD", help="Keep only paragraphs containing any of these words.")
    p.add_argument("--exclude", nargs="+", default=[], metavar="WORD", help="Drop paragraphs containing any of these words.")
    p.add_argument("--drop-references", action="store_true", help="Stop reading at a References/Bibliography heading.")
    p.add_argument("--text-only", action="store_true", help="Print the cleaned text and exit (no model, no audio).")
    p.add_argument("--save-text", type=Path, default=None, help="Also save the cleaned text to this file.")
    p.add_argument("--keep-parts", action="store_true", help="Keep the per-section part files after merging.")
    p.add_argument("--speed", type=float, default=1.0, help="Speaking speed (default 1.0).")
    p.add_argument("--seed", type=int, default=0, help="Seed, for a consistent voice between runs (default 0).")
    p.add_argument("--variant", default="int8", help="Model variant (default: int8).")
    p.add_argument("--device", default=None, help="cuda / mps / cpu (default: auto).")
    p.add_argument("--debug", "-v", "--verbose", action="store_true",
                   help="Verbose log: pid, active stage, RAM/CPU/GPU memory, timings, warnings, per-batch stats.")
    p.add_argument("--heartbeat", type=float, default=10.0, metavar="SEC",
                   help="With --debug: seconds between resource heartbeats (default 10, 0 = off).")
    return p


def prepare_text(args: argparse.Namespace) -> List[str]:
    is_pdf = args.source.suffix.lower() == ".pdf"
    if is_pdf:
        with stage("pdf-extract"):
            raw = extract_pages(args.source, args.pages)
        if not any(page.strip() for page in raw):
            sys.exit("ERROR: no text layer found. This looks like a scanned PDF; OCR is not supported yet.")
        with stage("text-clean"):
            cleaned = clean_pages(raw, args.drop_references)
    else:
        if args.pages:
            log.warning("--pages is ignored for non-PDF files.")
        with stage("text-read"):
            raw_text = args.source.read_text(encoding="utf-8")
        with stage("text-clean"):
            cleaned = clean_text_file(raw_text, args.drop_references)

    paragraphs = filter_paragraphs(cleaned, args.search, args.exclude)
    log.debug("paragraphs: %d after cleaning, %d after search/exclude filters", len(cleaned), len(paragraphs))
    if not paragraphs:
        sys.exit("ERROR: nothing left to read after filtering.")

    words = sum(len(p.split()) for p in paragraphs)
    if is_pdf:
        log.info("%d page(s) → %d paragraph(s), %d words (~%.0f min of speech)", len(raw), len(paragraphs), words,
                 words / 150)
    else:
        log.info("%d paragraph(s), %d words (~%.0f min of speech)", len(paragraphs), words, words / 150)
    return paragraphs


def synthesize(args: argparse.Namespace, paragraphs: List[str], out: Path) -> None:
    import numpy as np

    with stage("import-reverb_tts"):
        from reverb_tts import TTS, Voice

    with stage("model-load"):
        t0 = time.time()
        log.info("Loading model…")
        tts = TTS.from_pretrained("software-mansion/Reverb-TTS", variant=args.variant, device=args.device)
        voice = Voice.load(str(args.voice))
        log.info("Model loaded in %.1f s (device=%s)", time.time() - t0, tts.device)
        log.debug("voice: %s, %.1f s reference, language=%s, sample_rate=%d", args.voice.name, voice.duration,
                  args.language, tts.sample_rate)

    chunks = to_chunks(paragraphs)
    rate = tts.sample_rate
    parts_dir = out.parent / f"{out.stem}_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for stale in parts_dir.glob(f"{out.stem}_part*.wav"):
        log.debug("removing stale part from an earlier run: %s", stale.name)
        stale.unlink()
    log.info("%d piece(s) to speak; finished sections appear in %s as they are made", len(chunks), parts_dir)

    parts: List[Path] = []
    audio_seconds, started = 0.0, time.time()
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        number = len(parts) + 1
        with stage(f"generate part {number}"):
            log.debug("pieces %d-%d of %d, %d chars: %s", start + 1, start + len(batch), len(chunks),
                      sum(len(t) for t, _ in batch), " | ".join(t[:40] for t, _ in batch))
            t0 = time.perf_counter()
            takes = tts.generate([text for text, _ in batch], voice=voice, language=args.language,
                                 speed=args.speed, seed=args.seed + start)
            took = time.perf_counter() - t0

        pieces = []
        for take, (_, ends_paragraph) in zip(takes, batch):
            pieces += [take, np.zeros(int((PAUSE_PARAGRAPH if ends_paragraph else PAUSE_SENTENCE) * rate), np.float32)]
        wav = np.concatenate(pieces).astype(np.float32)
        part_path = parts_dir / f"{out.stem}_part{number:03d}.wav"
        with stage(f"write part {number}"):
            write_wav(part_path, wav, rate)
        parts.append(part_path)

        seconds = len(wav) / rate
        audio_seconds += seconds
        done = start + len(batch)
        elapsed = time.time() - started
        eta = elapsed / done * (len(chunks) - done)
        log.info("  %d/%d pieces · %s ready (%.0f s of audio) · elapsed %.0f s · ~%.0f s left",
                 done, len(chunks), part_path.name, seconds, elapsed, eta)
        log.debug("batch stats: generate=%.1fs audio=%.1fs speed=%.2fx realtime | per-piece audio: %s | %s", took,
                  seconds, seconds / took if took else 0, [round(len(t) / rate, 1) for t in takes],
                  fmt_snapshot(snapshot()))
        for take, (text, _) in zip(takes, batch):
            if len(take) / rate < 0.5:
                log.warning("a piece came out only %.1f s long (text starts: %r) — the voice reference may be unsuitable",
                            len(take) / rate, text[:50])
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and getattr(torch, "mps", None) and torch.backends.mps.is_available():
            torch.mps.empty_cache()

    with stage("merge-parts"):
        total = merge_parts(parts, out, rate)
    if not args.keep_parts:
        for part in parts:
            part.unlink()
        with contextlib.suppress(OSError):
            parts_dir.rmdir()
        log.debug("deleted %d part file(s)", len(parts))
    log.info("✓ %s  (%.1f min)", out, total / 60)


def main() -> None:
    args = build_parser().parse_args()
    setup_logging(args.debug)
    heartbeat = None
    if args.debug and args.heartbeat > 0 and not args.text_only:
        heartbeat = Heartbeat(args.heartbeat)
        heartbeat.start()
    log_environment(args)
    try:
        if not args.source.is_file():
            sys.exit(f"ERROR: file not found: {args.source}")
        paragraphs = prepare_text(args)

        if args.save_text:
            args.save_text.write_text("\n\n".join(paragraphs), encoding="utf-8")
            log.info("Cleaned text saved to %s", args.save_text)
        if args.text_only:
            print("\n\n".join(paragraphs))  # the result itself, not a log line
            return

        if not args.voice.is_file():
            sys.exit(f"ERROR: voice file not found: {args.voice}\n"
                     f"Create one: python3 demo.py -r <3-10 s clip> -t \"<its transcript>\" --save-voice {args.voice.name}")
        out = args.output or default_output(args.source)
        out.parent.mkdir(parents=True, exist_ok=True)
        synthesize(args, paragraphs, out)
    except KeyboardInterrupt:
        log.warning("Interrupted. Finished sections stay in the *_parts folder next to the output.")
        sys.exit(130)
    finally:
        if heartbeat:
            heartbeat.stop()
        log.debug("exit | %s", fmt_snapshot(snapshot()))


if __name__ == "__main__":
    main()
