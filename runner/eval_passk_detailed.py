# runner/eval_passk_detailed.py
"""
Run multi-model, multi-attempt evaluation on the the benchmark and log per-attempt results.

Usage (inside Docker, from project root):

    docker run --rm `
      -e OPENROUTER_API_KEY=$env:OPENROUTER_API_KEY `
      -v "${PWD}:/work" -w /work llm-coding-bench:latest `
      python3 runner/eval_passk_detailed.py `
        --lang Ada `
        --models anthropic/claude-3.5-sonnet openai/gpt-5.1 `
        --k 10 `
        --start-seed 0

This will write two files under meta/runs:

    - attempts_<lang>_<timestamp>.csv   (one row = model, task_id, attempt)
    - attempts_<lang>_<timestamp>.jsonl (same info, but with richer fields)

Notes
-----
* This script *does not* assume a fixed signature for `eval_code_on_tests` or `sanitize_code`.
  It inspects their Python signatures at runtime and fills arguments by name.
* By default, it uses task["instruction"] (or "prompt") as the natural-language instruction.
  If your schema differs, you can tweak `build_user_prompt` below.
"""

import argparse
import concurrent.futures
import csv
import hashlib
import inspect
import json
import os
import pathlib
import platform
import subprocess
import random
import re
import sys
import threading
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import urllib.request
import urllib.error
import http.client

# Wire up scripts/ on the import path and pull in shared helpers.
HERE = pathlib.Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import eval_code_on_tests, sanitize_code, ROOT  # type: ignore


API = os.environ.get("OPENROUTER_API_BASE", "https://openrouter.ai/api/v1/chat/completions")
API_KEY = os.environ.get("OPENROUTER_API_KEY")

# Optional metadata headers used by OpenRouter but not strictly required.
DEFAULT_REFERRER = os.environ.get("OPENROUTER_REFERRER", "")
DEFAULT_TITLE = os.environ.get("OPENROUTER_TITLE", "llm-coding-bench-eval")


# ---- Adaptive per-model pacing to reduce 429s (rate limit exceeded) ----
_RATE_LOCK = threading.Lock()
_MODEL_NEXT_TIME: Dict[str, float] = {}      # next allowed request time (epoch seconds)
_MODEL_MIN_INTERVAL: Dict[str, float] = {}  # spacing between requests (seconds)


def _rate_throttle_before_request(model: str) -> None:
    """Cross-thread per-model throttle.

    If we have learned a min_interval for this model (e.g. from 429 errors),
    enforce spacing between requests to avoid repeated 429s.
    """
    while True:
        with _RATE_LOCK:
            now = time.time()
            next_t = _MODEL_NEXT_TIME.get(model, 0.0)
            min_int = _MODEL_MIN_INTERVAL.get(model, 0.0)
            if now >= next_t:
                # Reserve next slot for this model to prevent bursts
                if min_int > 0:
                    _MODEL_NEXT_TIME[model] = now + min_int
                return
            sleep_s = max(0.0, next_t - now)
        time.sleep(sleep_s)


def _rate_apply_penalty(model: str, wait_s: float) -> None:
    """After a 429, push out the next allowed time."""
    with _RATE_LOCK:
        now = time.time()
        _MODEL_NEXT_TIME[model] = max(_MODEL_NEXT_TIME.get(model, 0.0), now + max(0.0, wait_s))


def _rate_update_from_limit(model: str, limit_rpm: Optional[int]) -> None:
    """Learn RPM spacing from a rate limit value."""
    if not limit_rpm or limit_rpm <= 0:
        return
    with _RATE_LOCK:
        min_int = 60.0 / float(limit_rpm)
        prev = _MODEL_MIN_INTERVAL.get(model, 0.0)
        _MODEL_MIN_INTERVAL[model] = max(prev, min_int)


def _parse_limit_rpm(text: str) -> Optional[int]:
    """Extract RPM limit from either headers-in-body or human-readable message."""
    # e.g. "limited to 20 requests per minute"
    m = re.search(r"limited\s+to\s+(\d+)\s+requests\s+per\s+minute", text, flags=re.I)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    # sometimes OpenRouter embeds X-RateLimit-Limit in the error JSON metadata
    try:
        j = json.loads(text)
        hdrs = ((j.get("error") or {}).get("metadata") or {}).get("headers") or {}
        lim = hdrs.get("X-RateLimit-Limit") or hdrs.get("x-ratelimit-limit")
        if lim is not None:
            return int(lim)
    except Exception:
        pass
    return None


def _parse_reset_epoch_s(text: str) -> Optional[float]:
    """Extract rate-limit reset (epoch seconds) from error JSON metadata if present."""
    try:
        j = json.loads(text)
        hdrs = ((j.get("error") or {}).get("metadata") or {}).get("headers") or {}
        reset = hdrs.get("X-RateLimit-Reset") or hdrs.get("x-ratelimit-reset")
        if reset is None:
            return None
        reset_ms = int(reset)
        return reset_ms / 1000.0 if reset_ms > 10_000_000_000 else float(reset_ms)
    except Exception:
        return None


@dataclass
class AttemptResult:
    run_id: str
    lang: str
    model: str
    task_id: str
    attempt_idx: int
    seed: int
    passed: bool
    status: str
    error_summary: str
    latency_s: float

    # Lightweight API diagnostics (do not require saving full API responses)
    finish_reason: Optional[str] = None
    completion_tokens: Optional[int] = None

    # Extra reproducibility hooks (small but high value)
    response_id: Optional[str] = None
    native_finish_reason: Optional[str] = None
    resolved_model: Optional[str] = None

    # Error diagnostics (populated when status == api_error)
    api_error_code: Optional[int] = None
    api_provider: Optional[str] = None



def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_info(repo_root: pathlib.Path) -> Dict[str, Any]:
    """Best-effort git commit / dirty status for reproducibility."""
    info: Dict[str, Any] = {}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root)).decode("utf-8", errors="replace").strip()
        info["commit"] = commit
    except Exception:
        info["commit"] = None
    try:
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(repo_root)).decode("utf-8", errors="replace")
        info["dirty"] = bool(status.strip())
    except Exception:
        info["dirty"] = None
    return info

def load_tasks(lang: str) -> List[Dict[str, Any]]:
    bench_path = ROOT / "benchmark" / f"{lang}.jsonl"
    if not bench_path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {bench_path}")
    tasks: List[Dict[str, Any]] = []
    with bench_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
    return tasks


def build_user_prompt(task: Dict[str, Any], lang: str) -> str:
    """
    Build the user-facing prompt given the task JSON object.

    The user prompt should explain the task itself plus any optional signature
    or starter code. I/O policy stays in the system prompt so it is enforced
    consistently across tasks.
    """
    instruction = (
        task.get("instruction")
        or task.get("prompt")
        or task.get("description")
        or ""
    )
    if not isinstance(instruction, str):
        instruction = str(instruction)

    # Some tasks include a function signature or stub (for function-style tasks).
    extra_context = task.get("signature") or task.get("stub") or ""
    if extra_context and not isinstance(extra_context, str):
        extra_context = str(extra_context)

    if extra_context:
        # Remind the model to preserve the provided shell when a stub exists.
        return (
            f"{instruction}\n\n"
            "You are given the following starter code or function signature:\n"
            f"{extra_context}\n\n"
            "Use this signature and complete the implementation so that the program "
            "solves the task and strictly follows the input/output format."
        )
    else:
        # Pure I/O tasks only need the natural-language description.
        return instruction


def build_system_prompt(lang: str) -> str:
    """
    Build the language-specific system prompt.

    Lisp, OCaml, and D keep their specialized prompts from openrouter_ab.py;
    other languages use the shared generic template.
    """
    if lang == "Lisp":
        return (
            "You are a Common Lisp expert. "
            "Write a single-file program that can be run with `sbcl --script file.lisp`. "
            "Use only standard Common Lisp; do NOT use Quicklisp, external libraries, or asdf systems. "
            "The program must read from standard input and write ONLY the required output to standard output, "
            "with no extra prompts or explanations. No comments, no markdown."
        )
    elif lang == "OCaml":
        return (
            "You are an OCaml expert. "
            "Write a single-file OCaml program that can be run with `ocaml file.ml`. "
            "The program must read from standard input (e.g. using `read_line ()` or `input_line stdin`) "
            "and print ONLY the required outputs using `print_endline` or `Printf.printf`, "
            "with no extra prompts, debug prints, comments, or markdown."
        )
    elif lang == "D":
        return (
            "You are a D language expert. "
            "Write a single-file D program with a `void main()` entry point. "
            "Use `import std.stdio;` and read input via `readln()` from stdin, "
            "then print ONLY the required outputs using `writeln(...)`. "
            "Do not print any extra prompts, debug information, comments, or markdown."
        )
    elif lang == "Fortran":
        return (
            "You are a modern Fortran (Fortran 90+) expert. "
            "Write a COMPLETE Fortran program (not just a function or module) that can be "
            "compiled with `gfortran` into an executable. The program must define a main "
            "program block (e.g., `program main` ... `end program main`) and no external main "
            "is assumed. The program must read all input from standard input (stdin) using "
            "Fortran I/O (e.g., `read(*,*) ...`) and write ONLY the required outputs to "
            "standard output (stdout) using `print *,` or `write(*,*)`. "
            "Do not define only procedures without a main program. No comments, no prompts, no markdown."
        )
    elif lang == "Prolog":
        return (
            "You are a SWI-Prolog expert. "
            "Write a COMPLETE Prolog program that can be run with "
            "`swipl -q -f solution.pl -g main -t halt`. "
            "Your code MUST define a `main/0` predicate that reads all input from standard input "
            "and writes ONLY the required outputs to standard output using `write/1`, `writeln/1`, etc. "
            "Do not rely on top-level interactive queries; everything must be driven from `main/0`. "
            "Do not print prompts or debug information. No comments, no markdown."
        )
    elif lang == "Octave":
        return (
            "You are a GNU Octave expert. "
            "Write a single-file Octave SCRIPT (not just a function definition) that can be run with "
            "`octave -qf solution.m < input.txt`. "
            "The script must read from standard input (stdin) and then print ONLY the required outputs "
            "to standard output (stdout) using printf or disp, with no extra text, prompts, or debug prints. "
            "Do NOT define a function without calling it; top-level code must perform the I/O and computation. "
            "Do not wrap the solution in markdown fences."
        )
    elif lang == "COBOL":
        return (
            "You are a COBOL (GnuCOBOL / cobc) expert. "
            "Return ONLY a complete COBOL program in a single file. "
            "The program must read all input from standard input and write ONLY the required output to standard output. "
            "Do not print prompts or extra text. No comments, no markdown. "
            "Use a single main program with `PROGRAM-ID. MAIN.` and standard COBOL constructs supported by GnuCOBOL. "
            "(The evaluator compiles with free-format enabled, so normal indentation is fine.)"
        )
    elif lang == "Tcl":
        return (
            "You are a Tcl expert. "
            "Write a single-file Tcl script runnable with `tclsh solution.tcl`. "
            "The program must read from standard input (e.g., `set data [read stdin]`) "
            "and parse tokens consistently (e.g., `set tok [split $data]`). "
            "Print ONLY the required output to standard output (use `puts -nonewline` or `puts`), "
            "with no extra prompts, debug prints, comments, or markdown."
        )
    elif lang == "REXX":
        return (
            "You are a REXX expert (Regina REXX on Linux). "
            "Write a single-file REXX program runnable with `rexx solution.rexx` (or `regina solution.rexx`). "
            "Start the file with `/* REXX */`. "
            "Read all input from stdin (e.g., `do while lines() > 0; s = linein(); ...; end`) "
            "and parse tokens reliably (e.g., accumulate into one string and normalize spaces). "
            "Output ONLY the required answer using `say` (or `call charout`) with no extra text, "
            "no prompts, no extra comments (aside from the required header), and no markdown."
        )
    else:
        return (
            f"You are a {lang} expert. "
            "Return ONLY executable code that reads from standard input (stdin) and "
            "writes the required outputs to standard output (stdout). "
            "Do not print any extra prompts, debug information, comments, or markdown. "
            "Do not wrap the code in markdown fences."
        )


def call_model(
    model: str,
    lang: str,
    task: Dict[str, Any],
    max_tokens: int,
    temperature: float,
    seed: Optional[int],
    timeout_s: float,
    reasoning_effort: Optional[str],
    provider_prefs: Optional[Dict[str, Any]],
    reasoning_enabled: Optional[bool],
    max_retries: int,
) -> Tuple[str, Dict[str, Any]]:
    """
    Call OpenRouter chat/completions API with some robustness for reasoning models.

    - max_tokens > 0: send both max_tokens and max_completion_tokens
    - max_tokens == 0: do NOT send any max tokens (use provider defaults), like verify_passk
    - reasoning_effort: optional OpenAI-style control for reasoning models
    - max_retries: retry on transient HTTP / JSON errors
    """
    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set in the environment.")

    system_prompt = build_system_prompt(lang)
    user_prompt = build_user_prompt(task, lang)

    base_body: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }


    # Optional OpenRouter provider routing (order/only/ignore/etc.)
    if provider_prefs:
        base_body["provider"] = provider_prefs

    # A value of 0 means "no explicit cap"; let the provider decide.
    if max_tokens and max_tokens > 0:
        base_body["max_tokens"] = max_tokens
        # Some OpenAI routes also use max_completion_tokens; send both for compatibility.
        if model.startswith("openai/"):
            base_body["max_completion_tokens"] = max_tokens

    # Unified OpenRouter reasoning controls: reasoning.effort / reasoning.enabled.
    reasoning: Dict[str, Any] = {}
    if reasoning_effort is not None:
        reasoning["effort"] = reasoning_effort
    if reasoning_enabled is not None:
        reasoning["enabled"] = bool(reasoning_enabled)
    if reasoning:
        base_body["reasoning"] = reasoning

    if seed is not None:
        base_body["seed"] = int(seed)

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }
    if DEFAULT_REFERRER:
        headers["HTTP-Referer"] = DEFAULT_REFERRER
    if DEFAULT_TITLE:
        headers["X-Title"] = DEFAULT_TITLE

    last_err: Optional[Exception] = None
    last_http_code: Optional[int] = None
    last_err_body: str = ""
    last_headers: Dict[str, str] = {}

    for attempt in range(max_retries):
        # Global pacing (cross-thread) to reduce burst 429s for low-RPM models.
        _rate_throttle_before_request(model)
        body_bytes = json.dumps(base_body).encode("utf-8")
        req = urllib.request.Request(API, data=body_bytes, method="POST", headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            last_http_code = int(getattr(e, "code", 0)) or None
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            last_err_body = err_body
            # Some provider quota/config errors are not retriable; fail fast.
            if last_http_code == 400 and re.search(r"FreeTierOnly|use free tier only|AllocationQuota\.FreeTierOnly", err_body, flags=re.I):
                last_err = RuntimeError(f"HTTPError {e.code}: {err_body}")
                # Mark as non-retriable by breaking out of retry loop.
                break

            # Pull a few useful headers if present
            try:
                h = getattr(e, "headers", None)
                if h is not None:
                    last_headers = {k: h.get(k) for k in ["Retry-After", "X-RateLimit-Limit", "X-RateLimit-Reset"] if h.get(k) is not None}
            except Exception:
                last_headers = {}

            # Learn RPM spacing if OpenRouter includes it in the error body
            if last_http_code == 429:
                limit_rpm = _parse_limit_rpm(err_body)
                _rate_update_from_limit(model, limit_rpm)

            last_err = RuntimeError(f"HTTPError {e.code}: {err_body}")
        except urllib.error.URLError as e:
            last_http_code = None
            last_err_body = ""
            last_headers = {}
            last_err = RuntimeError(f"URLError: {e.reason}")
        except http.client.IncompleteRead as e:
            last_http_code = None
            last_err_body = ""
            last_headers = {}
            last_err = RuntimeError(f"IncompleteRead: {e}")
        else:
            last_http_code = None
            last_err_body = ""
            last_headers = {}
            # HTTP succeeded; now parse the JSON payload.
            try:
                data = json.loads(raw_body)
            except json.JSONDecodeError as e:
                last_err = RuntimeError(f"Invalid JSON from OpenRouter: {e}; body={raw_body[:1000]!r}")
            else:
                choices = data.get("choices") or []
                if not choices:
                    last_err = RuntimeError(f"No choices in response: {raw_body[:1000]!r}")
                else:
                    message = choices[0].get("message") or {}
                    content = message.get("content", "")

                    # Content can arrive as a list in some OpenAI-style responses.
                    if isinstance(content, list):
                        parts: List[str] = []
                        for part in content:
                            if isinstance(part, dict) and "text" in part:
                                parts.append(str(part["text"]))
                            else:
                                parts.append(str(part))
                        text = "".join(parts)
                    else:
                        text = str(content or "")

                    # Empty content is usually a gateway/upstream glitch or a response
                    # that only contains reasoning metadata. Retry instead of scoring it.
                    if text.strip() == "":
                        last_err = RuntimeError("Empty content in response")
                        last_err_body = raw_body
                    else:
                        return text, {"request": base_body, "response": data}

        # Reaching this point means this round failed due to HTTP/JSON/choices issues.
        if attempt < max_retries - 1:
            # Default exponential backoff + jitter
            wait_s = min(60.0, 2.0 * (2 ** attempt))
            jitter = random.uniform(0.0, 1.0)

            # Smarter 429 handling: respect reset hints when available
            if last_http_code == 429:
                # Prefer explicit Retry-After header if present
                ra = last_headers.get("Retry-After")
                if ra is not None:
                    try:
                        wait_s = max(wait_s, float(ra))
                    except Exception:
                        pass

                # If OpenRouter provided X-RateLimit-Reset in the body metadata, wait until reset
                reset_epoch = _parse_reset_epoch_s(last_err_body)
                if reset_epoch is not None:
                    wait_s = max(wait_s, max(0.0, reset_epoch - time.time()))

                # Upstream may rate-limit without providing reset headers; cool down more aggressively.
                if reset_epoch is None and ra is None and re.search(r"temporarily rate-limited upstream|rate-limited upstream", last_err_body, flags=re.I):
                    wait_s = max(wait_s, min(300.0, 30.0 * (2 ** attempt)))

                # Push out the next allowed time so other threads don't immediately re-burst
                _rate_apply_penalty(model, wait_s + jitter)

            wait_s = wait_s + jitter
            print(
                f"[call_model] {model} attempt {attempt+1} failed: {last_err} (retry in {wait_s:.1f}s)",
                file=sys.stderr,
            )
            time.sleep(wait_s)
        else:
            # The final retry failed as well.
            raise RuntimeError(f"call_model failed after {max_retries} attempts: {last_err}")

    # This path should be unreachable.
    raise RuntimeError(f"call_model failed after {max_retries} attempts: {last_err}")


def dynamic_sanitize(code_raw: str, lang: str) -> str:
    """
    Call sanitize_code but adapt to either (code) or (code, lang) signatures.
    """
    sig = inspect.signature(sanitize_code)
    params = list(sig.parameters.values())
    if len(params) == 1:
        return sanitize_code(code_raw)  # type: ignore[arg-type]
    else:
        # Assume first arg is code, second is language.
        return sanitize_code(code_raw, lang)  # type: ignore[arg-type]


def dynamic_eval(task: Dict[str, Any], code: str, lang: str, timeout: float = 10.0) -> Any:
    """
    Evaluate code with the repository's eval_code_on_tests helper using task["tests"].
    """
    tests = task.get("tests", [])
    if not isinstance(tests, list):
        raise ValueError(f"task['tests'] is not a list for task_id={task.get('task_id')}")
    return eval_code_on_tests(lang=lang, code=code, tests=tests, timeout=timeout)


def interpret_eval_result(result: Any) -> Tuple[bool, str, str]:
    """
    Normalize eval_code_on_tests output into (passed, fine_grained_status, error_summary).

    Fine-grained statuses include at least:
        - "OK"
        - "COMPILE_ERROR"
        - "TIMEOUT"
        - "RUNTIME_ERROR"
        - "WRONG_ANSWER"
        - "api_error" (used in the run_single_job exception path)
    """
    # Defaults.
    passed = False
    status = "UNKNOWN"
    error_summary = ""

    # 1) eval_code_on_tests returns a dict in this repository.
    if isinstance(result, dict):
        ok = bool(result.get("ok", False))
        base_status = str(result.get("status", "")).upper()

        # All tests passed.
        if ok and base_status == "OK":
            passed = True
            status = "OK"
            return passed, status, error_summary

        # Compilation failed.
        if base_status == "COMPILE_ERROR":
            passed = False
            status = "COMPILE_ERROR"
            stderr = result.get("stderr", "")
            if not isinstance(stderr, str):
                stderr = str(stderr)
            error_summary = stderr.replace("\n", " ")[:400]
            return passed, status, error_summary

        # Failure during execution or judging.
        if base_status == "FAIL":
            last = result.get("last") or {}
            rc = last.get("rc")
            out = last.get("out", "")
            err = last.get("err", "")

            if not isinstance(out, str):
                out = str(out)
            if not isinstance(err, str):
                err = str(err)
            err_upper = err.upper()

            # Refine the failure class.
            if rc == -999 or "TIMEOUT" in err_upper:
                passed = False
                status = "TIMEOUT"
                error_summary = f"TIMEOUT rc={rc} err={err[:200]}"
            elif rc not in (0, None):
                # A non-zero return code is effectively a runtime error.
                passed = False
                status = "RUNTIME_ERROR"
                error_summary = f"RUNTIME_ERROR rc={rc} err={err[:200]}"
            else:
                # rc == 0 with FAIL usually means output mismatch.
                passed = False
                status = "WRONG_ANSWER"
                error_summary = (
                    "WRONG_ANSWER: program ran but output did not match expected; "
                    f"last_out={out[:200]!r}"
                )

            error_summary = error_summary.replace("\n", " ")[:400]
            return passed, status, error_summary

        # Fallback for any future status extensions.
        passed = ok
        status = base_status or ("OK" if ok else "FAILED")
        return passed, status, error_summary

    # 2) Be conservative if eval_code_on_tests ever changes return type.
    try:
        passed = bool(result)
    except Exception:
        passed = False
    status = "OK" if passed else "FAILED"
    return passed, status, error_summary




def parse_openrouter_error_fields(err_text: str) -> Tuple[Optional[int], Optional[str]]:
    """Best-effort parse of OpenRouter error JSON from an exception string.

    We often see errors like:
      HTTPError 429: {"error": {..., "metadata": {"provider_name": "Parasail"}}}

    Returns:
      (error_code, provider_name)
    """
    if not err_text:
        return None, None
    # Try to extract the JSON object portion.
    jtxt = None
    start = err_text.find("{")
    end = err_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        cand = err_text[start:end+1]
        # Some errors embed a JSON string inside "raw"; keep outer object.
        jtxt = cand
    if not jtxt:
        return None, None
    try:
        j = json.loads(jtxt)
    except Exception:
        return None, None
    err = (j.get("error") or {})
    code = err.get("code")
    provider = (err.get("metadata") or {}).get("provider_name")
    try:
        code_i = int(code) if code is not None else None
    except Exception:
        code_i = None
    provider_s = str(provider) if provider is not None else None
    return code_i, provider_s


def extract_api_diagnostics(
    api_meta: Optional[Dict[str, Any]]
) -> Tuple[Optional[str], Optional[str], Optional[int], Optional[str], Optional[str]]:
    """Extract lightweight diagnostics from the OpenRouter response JSON.

    OpenRouter's non-streaming Chat Completions response includes fields like:
      - id
      - model (the resolved model that was actually used)
      - choices[0].finish_reason and choices[0].native_finish_reason
      - usage.completion_tokens

    We store these in attempts logs so you can later query /api/v1/generation?id=... if needed.
    """
    finish_reason: Optional[str] = None
    native_finish_reason: Optional[str] = None
    completion_tokens: Optional[int] = None
    response_id: Optional[str] = None
    resolved_model: Optional[str] = None
    try:
        resp = (api_meta or {}).get("response") or {}
        response_id = resp.get("id")
        resolved_model = resp.get("model")
        choices = resp.get("choices") or []
        if choices:
            ch0 = choices[0] or {}
            finish_reason = ch0.get("finish_reason")
            native_finish_reason = ch0.get("native_finish_reason")
        usage = resp.get("usage") or {}
        ct = usage.get("completion_tokens")
        if ct is not None:
            completion_tokens = int(ct)
    except Exception:
        pass
    return finish_reason, native_finish_reason, completion_tokens, response_id, resolved_model



def iter_jobs(
    lang: str,
    models: List[str],
    tasks: List[Dict[str, Any]],
    k: int,
    start_seed: int,
) -> Iterable[Tuple[str, Dict[str, Any], int, int]]:
    """
    Yield (model, task, attempt_idx, seed) tuples.
    """
    def _det_seed(task_id: str, attempt_idx: int) -> int:
        # Deterministic across reruns and independent of model order.
        # Collisions across models/languages are fine; seed is only for sampling reproducibility.
        h = hashlib.sha256(f"{lang}|{task_id}".encode("utf-8")).digest()
        base = int.from_bytes(h[:8], "big", signed=False)
        # keep within signed 32-bit for maximum provider compatibility
        return int((start_seed + base + attempt_idx) % (2 ** 31 - 1))

    for model in models:
        for task in tasks:
            task_id = str(task.get("task_id", f"unknown_{id(task)}"))
            for attempt_idx in range(k):
                yield model, task, attempt_idx, _det_seed(task_id, attempt_idx)


def run_single_job(
    lang: str,
    model: str,
    task: Dict[str, Any],
    attempt_idx: int,
    seed: int,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    reasoning_effort: Optional[str],
    provider_prefs: Optional[Dict[str, Any]],
    reasoning_enabled: Optional[bool],
    max_retries: int,
    run_id: str,
) -> Tuple[AttemptResult, str, Optional[Dict[str, Any]]]:
    task_id = str(task.get("task_id", f"unknown_{id(task)}"))
    t0 = time.time()
    raw = ""
    api_meta: Optional[Dict[str, Any]] = None
    err_text: Optional[str] = None
    try:
        raw, api_meta = call_model(
            model=model,
            lang=lang,
            task=task,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            timeout_s=timeout_s,
            reasoning_effort=reasoning_effort,
            provider_prefs=provider_prefs,
            reasoning_enabled=reasoning_enabled,
            max_retries=max_retries,
        )
        code = dynamic_sanitize(raw, lang)
        eval_result = dynamic_eval(task, code, lang)
        passed, status, error_summary = interpret_eval_result(eval_result)
    except Exception as e:
        err_text = str(e)
        passed = False
        status = "api_error"
        error_summary = f"{type(e).__name__}: {e}"
        # Also store the exception in raw_completion for easier completions_*.jsonl debugging.
        if not raw:
            raw = f"__API_ERROR__ {error_summary}"
        if api_meta is None:
            api_meta = {'error': error_summary}
    latency_s = time.time() - t0
    finish_reason, native_finish_reason, completion_tokens, response_id, resolved_model = extract_api_diagnostics(api_meta)
    api_error_code: Optional[int] = None
    api_provider: Optional[str] = None
    if status == "api_error":
        api_error_code, api_provider = parse_openrouter_error_fields(err_text or error_summary)

    result = AttemptResult(
        run_id=run_id,
        lang=lang,
        model=model,
        task_id=task_id,
        attempt_idx=attempt_idx,
        seed=seed,
        passed=passed,
        status=status,
        error_summary=error_summary,
        latency_s=latency_s,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        response_id=response_id,
        native_finish_reason=native_finish_reason,
        resolved_model=resolved_model,
        api_error_code=api_error_code,
        api_provider=api_provider,
    )
    return result, raw, api_meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate models on benchmark/<lang>.jsonl with detailed per-attempt logging."
    )
    parser.add_argument(
        "--lang",
        required=True,
        help="Target language (must correspond to benchmark/<lang>.jsonl).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more OpenRouter model IDs.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of attempts per (model, task).",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="Global starting seed; incremented per-attempt.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help=(
            "Max completion tokens per call. For reasoning models this may need to be larger. "
            "If set to 0, max_tokens/max_completion_tokens will NOT be sent (use provider defaults, "
            "similar to verify_passk.py)."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["none", "minimal", "low", "medium", "high", "xhigh"],
        help=(
            "Optional reasoning_effort for reasoning models (OpenAI-style). "
            "If unset, provider default is used."
        ),
    )
    parser.add_argument(
        "--reasoning-enabled",
        type=str,
        default="omit",
        choices=["omit", "true", "false"],
        help=(
            "Optional OpenRouter reasoning.enabled control. "
            "omit = do not send reasoning.enabled; true/false = send explicitly. "
            "Tip: to *disable* reasoning, usually just set --reasoning-effort none (no need to set this)."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries for each API call on transient HTTP / JSON errors.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=120.0,
        help="HTTP timeout per API call (seconds).",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optional cap on number of tasks (for quick dry-runs).",
    )

    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run_id. If set, outputs will be written to attempts_<run_id>.* and you can resume later.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="If set, and attempts_<run_id>.jsonl already exists, skip already completed (model,task,attempt) rows.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Max parallel workers for API calls.",
    )

    parser.add_argument(
        "--provider-order",
        nargs="*",
        default=None,
        help=(
            "Optional OpenRouter provider routing: list of provider slugs to try in order (disables load balancing). "
            "Example: --provider-order atlas-cloud"
        ),
    )
    parser.add_argument(
        "--provider-only",
        nargs="*",
        default=None,
        help=(
            "Optional OpenRouter provider routing: only allow these provider slugs (disables load balancing). "
            "Example: --provider-only atlas-cloud"
        ),
    )
    parser.add_argument(
        "--provider-ignore",
        nargs="*",
        default=None,
        help=(
            "Optional OpenRouter provider routing: ignore these provider slugs. "
            "Example: --provider-ignore parasail"
        ),
    )
    parser.add_argument(
        "--provider-allow-fallbacks",
        type=str,
        default="omit",
        choices=["omit", "true", "false"],
        help=(
            "Optional OpenRouter provider routing: allow_fallbacks. "
            "omit = do not send; true/false = send explicitly."
        ),
    )
    parser.add_argument(
        "--provider-require-parameters",
        action="store_true",
        help="Optional OpenRouter provider routing: require_parameters=true (only use providers supporting all request params).",
    )

    parser.add_argument(
        "--save-api-responses",
        action="store_true",
        help="If set, save full OpenRouter request/response JSON to meta/runs/api_responses_<run_id>.jsonl for debugging.",
    )
    parser.add_argument(
        "--save-completions",
        action="store_true",
        help="If set, save raw model completions to meta/runs/completions_<run_id>.jsonl.",
    )

    parser.add_argument(
        "--no-run-meta",
        action="store_true",
        help="If set, do NOT write meta/runs/run_meta_<run_id>.json (reproducibility manifest).",
    )
    parser.add_argument(
        "--save-completions-models",
        nargs="*",
        default=None,
        help=(
            "Optional list of model IDs to save completions for. "
            "If omitted, save completions for all models when --save-completions is set."
        ),
    )
    args = parser.parse_args()

    # Optional OpenRouter provider routing preferences (provider.order / provider.only / provider.ignore / etc.)
    provider_prefs = None
    _pp: Dict[str, Any] = {}
    if args.provider_order:
        _pp["order"] = list(args.provider_order)
    if args.provider_only:
        _pp["only"] = list(args.provider_only)
    if args.provider_ignore:
        _pp["ignore"] = list(args.provider_ignore)
    if args.provider_allow_fallbacks != "omit":
        _pp["allow_fallbacks"] = (args.provider_allow_fallbacks == "true")
    if args.provider_require_parameters:
        _pp["require_parameters"] = True
    if _pp:
        provider_prefs = _pp


    tasks = load_tasks(args.lang)
    if args.max_tasks is not None:
        tasks = tasks[: args.max_tasks]

    run_id = args.run_id or f"{args.lang}_{int(time.time())}"
    print(
        f"[eval_passk_detailed] Lang={args.lang}, models={args.models}, "
        f"k={args.k}, tasks={len(tasks)}, run_id={run_id}"
    )

    # Create output dir early so metadata is written even if the run aborts mid-way.
    out_dir = ROOT / "meta" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_run_meta:
        try:
            bench_path = ROOT / "benchmark" / f"{args.lang}.jsonl"
            utils_path = SCRIPTS_DIR / "utils.py"
            this_script = HERE
            sys_prompt = build_system_prompt(args.lang)
            meta = {
                "run_id": run_id,
                "created_unix": int(time.time()),
                "created_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "lang": args.lang,
                "models": args.models,
                "k": args.k,
                "start_seed": args.start_seed,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "timeout_s": args.timeout_s,
                "max_workers": args.max_workers,
                "max_retries": args.max_retries,
                "reasoning_effort": args.reasoning_effort,
                "reasoning_enabled": args.reasoning_enabled,
                "provider_prefs": provider_prefs,
                "openrouter_api_base": API,
                "openrouter_referrer": DEFAULT_REFERRER,
                "openrouter_title": DEFAULT_TITLE,
                "python_version": sys.version,
                "platform": platform.platform(),
                "git": get_git_info(PROJECT_ROOT),
                "files": {
                    "benchmark_jsonl": str(bench_path),
                    "benchmark_sha256": sha256_file(bench_path) if bench_path.is_file() else None,
                    "utils_py": str(utils_path),
                    "utils_sha256": sha256_file(utils_path) if utils_path.is_file() else None,
                    "runner_script": str(this_script),
                    "runner_sha256": sha256_file(this_script) if this_script.is_file() else None,
                },
                "system_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest(),
            }
            meta_path = out_dir / f"run_meta_{run_id}.json"
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[eval_passk_detailed] Wrote run manifest: {meta_path}")
        except Exception as _e:
            print(f"[eval_passk_detailed] WARN: failed to write run manifest: {_e}", file=sys.stderr)


    # Prepare output file paths (append mode) and optional resume.
    csv_path = out_dir / f"attempts_{run_id}.csv"
    jsonl_path = out_dir / f"attempts_{run_id}.jsonl"
    completions_path = out_dir / f"completions_{run_id}.jsonl"
    api_path = out_dir / f"api_responses_{run_id}.jsonl"

    fieldnames = [
        "run_id",
        "lang",
        "model",
        "task_id",
        "attempt_idx",
        "seed",
        "passed",
        "status",
        "error_summary",
        "latency_s",
        "finish_reason",
        "native_finish_reason",
        "completion_tokens",
        "response_id",
        "resolved_model",
        "api_error_code",
        "api_provider",
    ]

    done_keys: set = set()
    if args.resume and jsonl_path.is_file():
        try:
            with jsonl_path.open("r", encoding="utf-8") as f_prev:
                for line in f_prev:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        done_keys.add((rec.get("model"), rec.get("task_id"), int(rec.get("attempt_idx"))))
                    except Exception:
                        continue
            print(f"[eval_passk_detailed] Resume enabled: found {len(done_keys)} completed attempts in {jsonl_path}")
        except Exception as _e:
            print(f"[eval_passk_detailed] WARN: resume read failed: {_e}", file=sys.stderr)

    # Build all jobs, then drop completed ones if resuming.
    all_jobs = list(
        iter_jobs(
            lang=args.lang,
            models=args.models,
            tasks=tasks,
            k=args.k,
            start_seed=args.start_seed,
        )
    )
    jobs = []
    for (model, task, attempt_idx, seed) in all_jobs:
        task_id = str(task.get("task_id", f"unknown_{id(task)}"))
        if (model, task_id, int(attempt_idx)) in done_keys:
            continue
        jobs.append((model, task, attempt_idx, seed))

    if done_keys:
        print(f"[eval_passk_detailed] Pending attempts this run: {len(jobs)} / {len(all_jobs)}")

    # Resolve tri-state reasoning_enabled: omit -> None (do not send), true/false -> bool
    reasoning_enabled: Optional[bool] = None
    if getattr(args, "reasoning_enabled", "omit") != "omit":
        reasoning_enabled = str(args.reasoning_enabled).lower() == "true"

    save_api_responses = args.save_api_responses
    save_completions = args.save_completions
    save_models_filter = set(args.save_completions_models or [])

    # Open writers in append mode so we don't lose progress if the run is interrupted.
    csv_needs_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    flush_every = 10
    written_new = 0
    completed_total = len(done_keys)

    with csv_path.open("a", encoding="utf-8", newline="") as f_csv, jsonl_path.open("a", encoding="utf-8") as f_jsonl:
        writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
        if csv_needs_header:
            writer.writeheader()
            f_csv.flush()

        f_comp = None
        f_api = None
        if save_completions:
            f_comp = completions_path.open("a", encoding="utf-8")
        if save_api_responses:
            f_api = api_path.open("a", encoding="utf-8")

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
                fut_to_job = {
                    ex.submit(
                        run_single_job,
                        args.lang,
                        model,
                        task,
                        attempt_idx,
                        seed,
                        args.max_tokens,
                        args.temperature,
                        args.timeout_s,
                        args.reasoning_effort,
                        provider_prefs,
                        reasoning_enabled,
                        args.max_retries,
                        run_id,
                    ): (model, str(task.get("task_id")), int(attempt_idx), int(seed))
                    for (model, task, attempt_idx, seed) in jobs
                }

                for fut in concurrent.futures.as_completed(fut_to_job):
                    model, task_id, attempt_idx, seed = fut_to_job[fut]
                    try:
                        res, raw, api_meta = fut.result()
                    except Exception as e:  # defensive
                        print(
                            f"[WARN] Job failed: model={model}, task_id={task_id}, attempt={attempt_idx}, seed={seed}, err={e}",
                            file=sys.stderr,
                        )
                        continue

                    # --- write attempt row (csv + jsonl) ---
                    row = asdict(res)
                    row["passed"] = int(bool(row.get("passed")))
                    writer.writerow(row)
                    f_jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")

                    written_new += 1
                    completed_total += 1

                    # --- optional raw completion dump ---
                    if save_completions and f_comp is not None:
                        if (not save_models_filter) or (model in save_models_filter):
                            f_comp.write(
                                json.dumps(
                                    {
                                        "run_id": run_id,
                                        "lang": args.lang,
                                        "model": model,
                                        "task_id": task_id,
                                        "attempt_idx": attempt_idx,
                                        "seed": seed,
                                        "response_id": row.get("response_id"),
                                        "raw_completion": raw,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )

                    # --- optional raw api dump ---
                    if save_api_responses and f_api is not None:
                        api_rec: Dict[str, Any] = {
                            "run_id": run_id,
                            "lang": args.lang,
                            "model": model,
                            "task_id": task_id,
                            "attempt_idx": attempt_idx,
                            "seed": seed,
                            "api": api_meta,
                        }
                        f_api.write(json.dumps(api_rec, ensure_ascii=False) + "\n")

                    # flush periodically
                    if written_new % flush_every == 0:
                        f_csv.flush()
                        f_jsonl.flush()
                        if f_comp is not None:
                            f_comp.flush()
                        if f_api is not None:
                            f_api.flush()

                    if completed_total % 50 == 0:
                        print(f"[progress] {completed_total}/{len(all_jobs)} attempts done...", flush=True)

        finally:
            f_csv.flush()
            f_jsonl.flush()
            if f_comp is not None:
                f_comp.flush()
                f_comp.close()
            if f_api is not None:
                f_api.flush()
                f_api.close()

    print(f"[eval_passk_detailed] Appended {written_new} attempts to:")
    print(f"  CSV:   {csv_path}")
    print(f"  JSONL: {jsonl_path}")
    if save_completions:
        print(f"[eval_passk_detailed] Completions JSONL: {completions_path}")
    if save_api_responses:
        print(f"[eval_passk_detailed] API responses JSONL: {api_path}")


if __name__ == "__main__":
    main()
