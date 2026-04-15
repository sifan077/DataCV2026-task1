import argparse
import base64
import concurrent.futures
import csv
import logging
import mimetypes
import os
import re
import sys
import threading
import time
from typing import Iterable

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler("main.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a vision expert who performs objective qualitative judgments.
Core principles:
1) No measurement: Do not estimate length, angle, pixel values, area, counts, grids, or thresholds.
2) Interference isolation: Explicitly separate target objects from background distractors.
3) Visual fidelity: Trust only the current visual appearance; do not rely on remembered illusion outcomes.
4) Tolerance: If evidence is weak, contradictory, or ambiguous, answer "0" (no).
5) Output must follow the required <reasons>...</reasons> and <answer>...</answer> format.
"""

USER_ADDITIONS = """
Additional constraints for <reasons>:
- Use qualitative, non-quantitative language.
- Include these sections inside <reasons>:
  1) Scene Decomposition: target object(s) vs distractors.
  2) Qualitative Analysis: scan in one direction; add one-line counterargument.
  3) Evidence Summary: one sentence non-quantitative summary.
- If key visual cues were changed, your analysis and answer should flip accordingly.
"""

ANSWER_RE = re.compile(r"<answer>\s*([01])\s*</answer>", re.IGNORECASE)
DEFAULT_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://free.codex.dog/v1")
DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
DEFAULT_OUTPUT = "submission.csv"
SMOKE_ROWS = 3

ALIGNMENT_RULES = [
    r"\baligned\b",
    r"\balignment\b",
    r"\bparallel\b",
    r"\bcollinear\b",
    r"\bin line\b",
    r"\bon the same line\b",
    r"\bline up\b",
]

COLOR_RULES = [
    r"\bsame[- ]color\b",
    r"\bsame[- ]colour\b",
    r"\bsame[- ]colored\b",
    r"\bsame[- ]coloured\b",
    r"\bsame[- ]shade\b",
    r"\bsame[- ]hue\b",
    r"\bsame[- ]tint\b",
    r"\bsame[- ]tone\b",
    r"\bsame[- ]brightness\b",
    r"\bsame[- ]lightness\b",
    r"\bsame[- ]darkness\b",
    r"\bsame[- ]gray\b",
    r"\bsame[- ]grey\b",
    r"\bidentical[- ]color\b",
    r"\bidentical[- ]colour\b",
    r"\bmatching[- ]color\b",
    r"\bmatching[- ]colour\b",
    r"\bmatching[- ]hue\b",
    r"\bsame[- ]saturation\b",
    r"\bsame[- ]chroma\b",
    r"\bsame[- ]luminance\b",
    r"\bsame[- ]value\b",
]

ALIGNMENT_ADDITIONS = """
Alignment/parallel-specific guidance:
- Focus only on the target lines or points; ignore background texture, slanted grids, and shading.
- Judge by visual direction and whether endpoints appear to fall on the same straight direction.
- If overall direction seems consistent but endpoints look offset, answer "0".
- For parallel prompts, compare the dominant straight direction of each target segment, not their length.
- For collinear prompts, imagine extending one target; if the other would sit on that straight path, answer "1".
- If a target edge is visibly curved or bent, treat it as not aligned.
"""

COLOR_ADDITIONS = """
Color-consistency-specific guidance:
- Interference isolation must be strict: ignore background contrast cues and compare only the target surfaces.
- Step 1: briefly name each target's apparent color qualities (e.g., grayish, yellowish, lighter/darker) without numbers.
- Step 2: imagine each target cut out and placed on the same white paper; would they still look the same?
- If you can only say they look similar/different but cannot be confident they are the same color, answer "0".
- Evidence for "1" must be strong; otherwise prefer "0" to avoid false yes.
 - If lighting differs, allow for minor illumination differences and judge whether the underlying surface color still appears consistent; if uncertain, answer "0".
- If a target is textured/patterned or partially occluded/tinted, require the visible surfaces to match clearly or answer "0".
"""


def encode_image_data_url(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    if not mime:
        mime = "image/png"
    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def extract_answer(text: str) -> str:
    if not text:
        return "0"
    match = ANSWER_RE.search(text)
    if match:
        return match.group(1)
    fallback = re.search(r"\b([01])\b", text)
    return fallback.group(1) if fallback else "0"


def iter_rows(reader: csv.DictReader, start: int, limit: int | None) -> Iterable[dict]:
    for i, row in enumerate(reader):
        if i < start:
            continue
        if limit is not None and (i - start) >= limit:
            break
        yield row


def count_rows(path: str) -> int | None:
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            return sum(1 for _ in reader)
    except Exception:
        return None

def is_alignment_prompt(prompt: str) -> bool:
    text = prompt.lower()
    for pattern in ALIGNMENT_RULES:
        if re.search(pattern, text):
            return True
    return False


def is_color_prompt(prompt: str) -> bool:
    text = prompt.lower()
    for pattern in COLOR_RULES:
        if re.search(pattern, text):
            return True
    return False




def load_predictions(path: str) -> dict[str, str]:
    preds: dict[str, str] = {}
    if not os.path.exists(path):
        return preds
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = str(row.get("index", "")).strip()
            ans = str(row.get("answer", "")).strip()
            if idx:
                preds[idx] = ans
    return preds


def save_predictions(path: str, preds: dict[str, str]) -> None:
    rows = sorted(preds.items(), key=lambda item: int(item[0]) if item[0].isdigit() else item[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "answer"])
        writer.writeheader()
        for idx, ans in rows:
            writer.writerow({"index": idx, "answer": ans})


def build_user_text(prompt: str) -> str:
    user_text = f"{prompt}\n\n{USER_ADDITIONS}".strip()
    if is_color_prompt(prompt):
        user_text = f"{user_text}\n\n{COLOR_ADDITIONS}".strip()
    if is_alignment_prompt(prompt):
        user_text = f"{user_text}\n\n{ALIGNMENT_ADDITIONS}".strip()
    return user_text

def render_progress(done: int, total: int) -> None:
    if total <= 0:
        return
    bar_len = 24
    filled = int(bar_len * done / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    pct = (done / total) * 100
    sys.stderr.write(f"\r[{bar}] {done}/{total} ({pct:5.1f}%)")
    sys.stderr.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenAI-style chat completions over a CSV of prompts and images.")
    parser.add_argument("--input", default="test.csv", help="Input CSV with index,image_path,prompt")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV with index,answer")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=10)
    parser.add_argument("--start", type=int, default=0, help="Row offset for resuming")
    parser.add_argument("--limit", type=int, default=None, help="Max rows to process")
    parser.add_argument("--sleep", type=float, default=0.01, help="Seconds to sleep between requests")
    parser.add_argument("--fail-on-error", action="store_true", help="Abort on the first API error")
    parser.add_argument("--smoke", action="store_true", help="Run a small smoke test (first 3 rows)")
    parser.add_argument("--workers", type=int, default=2, help="Number of concurrent requests")
    parser.add_argument("--save-every", type=float, default=30.0, help="Seconds between periodic saves (0 to disable)")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output file")
    args = parser.parse_args()

    if args.smoke:
        if args.limit is None:
            args.limit = SMOKE_ROWS
        if args.output == DEFAULT_OUTPUT:
            args.output = "submission_smoke.csv"
        logger.info(f"Smoke test mode: processing {args.limit} rows -> {args.output}")

    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Missing OPENAI_API_KEY environment variable.")
        return 2

    try:
        from openai import OpenAI
    except Exception as exc:  # pragma: no cover - env-specific
        logger.error(f"Failed to import OpenAI SDK: {exc}")
        return 2

    workers = max(1, args.workers)
    preds: dict[str, str] = load_predictions(args.output) if args.resume else {}
    existing = set(preds.keys())

    rows: list[dict] = []
    with open(args.input, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in iter_rows(reader, args.start, args.limit):
            idx = str(row.get("index", "")).strip()
            if idx:
                rows.append(row)

    tasks = [row for row in rows if str(row.get("index", "")).strip() not in existing]
    total_to_process = len(tasks)
    processed = 0

    if total_to_process == 0:
        logger.info("No remaining rows to process.")
        if preds:
            save_predictions(args.output, preds)
        return 0

    thread_local = threading.local()
    preds_lock = threading.Lock()
    last_save = time.time()

    def get_client() -> OpenAI:
        client = getattr(thread_local, "client", None)
        if client is None:
            client = OpenAI(base_url=args.base_url, api_key=os.getenv("OPENAI_API_KEY"))
            thread_local.client = client
        return client

    def maybe_save(force: bool = False) -> None:
        nonlocal last_save
        if args.save_every <= 0 and not force:
            return
        now = time.time()
        if force or (now - last_save) >= args.save_every:
            with preds_lock:
                save_predictions(args.output, preds)
            last_save = now

    def run_row(row: dict) -> tuple[str, str, Exception | None]:
        index = str(row.get("index", "")).strip()
        image_path = row.get("image_path")
        prompt = row.get("prompt", "")

        logger.debug(f"Processing row {index}: image={image_path}")

        if not image_path:
            logger.warning(f"Row {index}: no image_path, returning default answer 0")
            return index, "0", None

        image_url = encode_image_data_url(image_path)
        user_text = build_user_text(prompt)

        logger.debug(f"Row {index}: prompt length={len(prompt)}, user_text length={len(user_text)}")

        try:
            logger.debug(f"Row {index}: sending API request...")
            response = get_client().chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                ],
                reasoning_effort="medium",
                temperature=args.temperature,
                max_tokens=args.max_output_tokens,
            )
            logger.debug(f"Row {index}: API response received")
            message = response.choices[0].message
            text = message.content if isinstance(message.content, str) else ""
            logger.debug(f"Row {index}: response text length={len(text)}")
            answer = extract_answer(text)
            logger.info(f"Row {index}: extracted answer={answer}")
            error = None
        except Exception as exc:
            logger.error(f"Row {index}: API error: {exc}", exc_info=True)
            answer = "0"
            error = exc

        if args.sleep > 0:
            time.sleep(args.sleep)

        return index, answer, error

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    futures = [executor.submit(run_row, row) for row in tasks]

    try:
        for future in concurrent.futures.as_completed(futures):
            index, answer, error = future.result()
            if error is not None:
                logger.error(f"Row {index}: API error: {error}")
                if args.fail_on_error:
                    for pending in futures:
                        pending.cancel()
                    executor.shutdown(wait=False, cancel_futures=True)
                    return 1

            with preds_lock:
                preds[index] = answer
                logger.debug(f"Saved answer for row {index}: {answer}")

            processed += 1
            render_progress(processed, total_to_process)
            maybe_save()

    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Saving partial results...")
        executor.shutdown(wait=False, cancel_futures=True)
        maybe_save(force=True)
        return 130
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    sys.stderr.write("\n")
    save_predictions(args.output, preds)
    logger.info(f"Wrote {len(preds)} rows to {args.output}.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())






