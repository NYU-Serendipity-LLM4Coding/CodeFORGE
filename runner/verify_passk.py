import argparse
import http.client
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]         # Repository root.
SCRIPTS_DIR = PROJECT_ROOT / "scripts" # Shared helper scripts.

# Ensure scripts/ is on the import path so shared helpers can be reused.
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from utils import sanitize_code, eval_code_on_tests, LANG, _run, ROOT

# Temporary work directory for compilation and one-off runs.
TMP_VERIFY = PROJECT_ROOT / ".tmp_verify"
TMP_VERIFY.mkdir(parents=True, exist_ok=True)

API = "https://openrouter.ai/api/v1/chat/completions"
KEY = os.environ.get("OPENROUTER_API_KEY")

def chat(model, messages, temperature=0.7, max_retries=3, seed=None):
    if not KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    # OpenRouter supports seed, which helps make pass@k sampling reproducible.
    if seed is not None:
        payload["seed"] = int(seed)
    body = json.dumps(payload).encode("utf-8")

    for attempt in range(max_retries):
        req = urllib.request.Request(
            API,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {KEY}",
                "HTTP-Referer": "http://localhost",
                "X-Title": "llm-coding-bench",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                raw = r.read()
            j = json.loads(raw.decode("utf-8", errors="replace"))
            return j["choices"][0]["message"]["content"]
        except (urllib.error.HTTPError,
                urllib.error.URLError,
                http.client.IncompleteRead) as e:
            # Let the caller decide what to do after the final retry fails.
            if attempt == max_retries - 1:
                raise
            # Otherwise back off briefly and retry.
            wait = 2 * (attempt + 1)
            print(f"[chat] {model} attempt {attempt+1} failed: {e} (retry in {wait}s)",
                  file=sys.stderr)
            time.sleep(wait)

def load_jsonl(fp):
    for line in pathlib.Path(fp).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            yield json.loads(line)

def append_jsonl(fp, obj):
    p = pathlib.Path(fp); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# Feedback helpers for verification retries.
def first_failure_detail(lang, code, tests):
    """
    Return (status, fail_input, stderr_excerpt).

    The expected output is never exposed; only the failing input is returned
    when feedback=full.
    """
    import tempfile

    cfg = LANG[lang]
    with tempfile.TemporaryDirectory(dir=TMP_VERIFY) as tdir:
        tdir = pathlib.Path(tdir)
        # Use the language-specific source extension, with Ada as a special case.
        ext = cfg['ext'] if lang != 'Ada' else '.adb'
        src = tdir / f"Main{ext}"
        exe = tdir / "prog"
        src.write_text(code, encoding="utf-8")

        # Compile if the language requires it.
        if cfg["compile"]:
            rc, out, err = _run(cfg["compile"].format(src=str(src), exe=str(exe)), timeout=20, cwd=tdir)
            if rc != 0:
                return ("COMPILE_ERROR", None, (err or "")[:300])

        # Run tests one by one to locate the first failure.
        for tt in tests:
            rc, out, err = _run(cfg["run"].format(src=str(src), exe=str(exe)),
                                inp=tt["input"], timeout=6, cwd=tdir)
            if rc != 0 or out.strip() != tt["output"].strip():
                return ("RUNTIME_OR_WRONG", tt["input"], (err or "")[:300])
    return ("OK", None, "")

def build_prompt(instruction, fb_mode, fail_status, fail_input, stderr_excerpt):
    hint = ""
    if fb_mode == "minimal":
        if fail_status == "COMPILE_ERROR":
            hint = f"\nNote: Your previous attempt had a compiler error. Fix compilation issues."
        elif fail_status == "RUNTIME_OR_WRONG":
            hint = "\nNote: Your previous attempt produced a wrong answer or crashed. Re-check I/O parsing and corner cases."
    elif fb_mode == "full":
        if fail_status == "COMPILE_ERROR":
            hint = f"\nNote: Your previous attempt had a compiler error:\n{stderr_excerpt}\nFix errors."
        elif fail_status == "RUNTIME_OR_WRONG":
            # Provide the failing input without revealing the expected output.
            hint = "\nNote: Your previous attempt failed on this input:\n" + fail_input
            hint += "\nDo not print explanations; only correct output."
    return instruction + hint

def sys_prompt_for_lang(lang: str) -> str:
    """Language-specific system prompt to reduce entrypoint / I/O / format failures."""
    if lang == "Lisp":
        return (
            "You are a Common Lisp expert. "
            "Write a single-file program that can be run with `sbcl --script file.lisp`. "
            "Use only standard Common Lisp; do NOT use Quicklisp, external libraries, or asdf systems. "
            "The program must read from standard input and write ONLY the required output to standard output, "
            "with no extra prompts or explanations. No comments, no markdown."
        )
    if lang == "OCaml":
        return (
            "You are an OCaml expert. "
            "Write a single-file OCaml program that can be run with `ocaml file.ml`. "
            "The program must read from standard input and print ONLY the required output. "
            "No extra prompts, debug prints, comments, or markdown."
        )
    if lang == "D":
        return (
            "You are a D language expert. "
            "Write a single-file D program with a `void main()` entry point. "
            "Use `import std.stdio;` and read input via stdin, then print ONLY the required output. "
            "Do not print any extra prompts, debug information, comments, or markdown."
        )
    if lang == "Prolog":
        return (
            "You are a SWI-Prolog expert. "
            "Write a COMPLETE Prolog program runnable with `swipl -q -f solution.pl -g main -t halt`. "
            "Your code MUST define a `main/0` predicate that reads stdin and writes ONLY the required output. "
            "Do not rely on top-level interactive queries. No prompts, no debug, no comments, no markdown."
        )
    if lang == "Fortran":
        return (
            "You are a modern Fortran (Fortran 90+) expert. "
            "Write a COMPLETE Fortran program (not just a function/module) with a main program block "
            "(e.g., `program main` ... `end program main`). "
            "Read stdin and write ONLY the required output to stdout. "
            "No prompts, no debug prints, no comments, no markdown."
        )
    if lang == "Octave":
        return (
            "You are a GNU Octave expert. "
            "Write a single-file Octave SCRIPT (not just a function definition) runnable with "
            "`octave -qf solution.m < input.txt`. "
            "Top-level code must perform I/O and computation. "
            "Print ONLY the required output; no extra text, prompts, debug prints, or markdown."
        )
    if lang == "COBOL":
        return (
            "You are a COBOL (GnuCOBOL / cobc) expert. "
            "Return ONLY a complete COBOL program in a single file. "
            "Read all input from stdin and write ONLY the required output to stdout. "
            "No prompts, no extra text, no comments, no markdown. "
            "Use a single main program with `PROGRAM-ID. MAIN.`."
        )
    if lang == "Tcl":
        return (
            "You are a Tcl expert. "
            "Write a single-file Tcl script runnable with `tclsh file.tcl`. "
            "Read from stdin (e.g., `set data [read stdin]`) and parse tokens reliably (e.g., `split`). "
            "Print ONLY the required output to stdout. No extra prompts, debug prints, comments, or markdown."
        )
    if lang == "REXX":
        return (
            "You are a REXX expert (Regina REXX on Linux). "
            "Write a single-file REXX program runnable with `rexx file.rexx` (or `regina file.rexx`). "
            "Start the file with `/* REXX */`. "
            "Read all input from stdin and parse tokens reliably. "
            "Output ONLY the required answer using `say` (or `call charout`). "
            "No extra text, no prompts, no extra comments (besides the required header), and no markdown."
        )
    return (
        f"You are a {lang} expert. "
        "Return ONLY executable code that reads from stdin and writes to stdout. "
        "No prompts, no debug prints, no comments, no markdown."
    )

# Generation wrapper that accepts an already-prepared feedback-aware prompt.
def gen_solution(model, lang, prompt_text, temperature=0.7, seed=0):
    sys_prompt = sys_prompt_for_lang(lang)
    messages = [{"role":"system","content":sys_prompt},{"role":"user","content":prompt_text}]
    return sanitize_code(chat(model, messages, temperature=temperature, seed=seed))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", default=str(ROOT / "data" / "incoming"))
    ap.add_argument("--verified_out", default=str(ROOT / "benchmark"))
    ap.add_argument("--unverified_out", default=str(ROOT / "data" / "unverified"))
    ap.add_argument("--use_existing_first", action="store_true",
                    help="Try the existing canonical_solution before sampling new ones")
    ap.add_argument("--start_seed", type=int, default=0)
    ap.add_argument("--feedback", choices=["none","minimal","full"], default="none",
                help="Feedback strength for the next attempt (minimal/full for verification, none for evaluation)")
    args = ap.parse_args()
    assert KEY, "Please set OPENROUTER_API_KEY"

    src_file = pathlib.Path(args.src) / f"{args.lang}.jsonl"
    ver_file = pathlib.Path(args.verified_out) / f"{args.lang}.jsonl"
    unv_file = pathlib.Path(args.unverified_out) / f"{args.lang}.jsonl"

    already_verified = set()
    if ver_file.exists():
        for obj in load_jsonl(ver_file):
            v = obj.get("verification", {})
            if v.get("verified"):
                already_verified.add(obj["task_id"])
    print(f"[verify_passk] Found {len(already_verified)} already-verified tasks in {ver_file}")

    report = {"lang": args.lang, "k": args.k, "model": args.model, "started_at": time.time(), "items":[]}
    total = okcnt = 0
    for task in load_jsonl(src_file):
        total += 1
        if task["task_id"] in already_verified:
            # Skip tasks that are already verified instead of writing duplicates.
            report["items"].append({"task_id": task["task_id"], "status":"SKIP(already)"})
            continue
        tests = task["tests"]; instr = task["instruction"]
        attempts = []
        # 0) Optionally try the existing canonical_solution first.
        if args.use_existing_first and task.get("canonical_solution"):
            r0 = eval_code_on_tests(args.lang, task["canonical_solution"], tests)
            attempts.append({"kind":"existing", "ok": r0["ok"], "status": r0["status"]})
            if r0["ok"]:
                task["canonical_solution"] = sanitize_code(task["canonical_solution"])
                task["verification"] = {"verified": True, "pass_k": f"pass@{args.k}", "verifier_model": "existing",
                                        "k": args.k, "seeds": [], "attempts": 1, "ts": time.time()}
                append_jsonl(ver_file, task); okcnt += 1
                report["items"].append({"task_id": task["task_id"], "status":"OK(existing)"})
                continue

        verified = False; passed_code = None
        fail_status = None; fail_input = None; fail_stderr = ""
        for i in range(args.start_seed, args.start_seed + args.k):
            prompt_now = build_prompt(instr, args.feedback, fail_status, fail_input, fail_stderr)
            try:
                code = gen_solution(args.model, args.lang, prompt_now, seed=i)
            except Exception as e:
                # Treat model-call failures (network, IncompleteRead, etc.) as failed attempts.
                print(f"[{task['task_id']}] model call failed on attempt {i}: {e}",
                    file=sys.stderr)
                last_err = str(e)
                fail_status = "MODEL_CALL_ERROR"
                attempts.append({"kind":"gen", "i": i, "ok": False, "status": "MODEL_CALL_ERROR", "error": last_err[:200]})
                continue
            r = eval_code_on_tests(args.lang, code, tests)
            attempts.append({"kind":"gen", "i": i, "ok": r["ok"], "status": r["status"]})
            if r["ok"]:
                verified = True; passed_code = sanitize_code(code); break
            if args.feedback != "none":
                fail_status, fail_input, fail_stderr = first_failure_detail(args.lang, code, tests)
            else:
                if r["status"] == "COMPILE_ERROR":
                    fail_status = "COMPILE_ERROR"
                else:
                    fail_status = "RUNTIME_OR_WRONG"

        if verified:
            gen_seeds = [a["i"] for a in attempts if a.get("kind") == "gen"]
            task["canonical_solution"] = passed_code
            task["verification"] = {"verified": True, "pass_k": f"pass@{args.k}",
                                    "verifier_model": args.model, "k": args.k,
                                    "seeds": gen_seeds, "attempts": len(attempts), "ts": time.time()}
            append_jsonl(ver_file, task); okcnt += 1
            report["items"].append({"task_id": task["task_id"], "status":"OK", "fail_status": None})
        else:
            gen_seeds = [a["i"] for a in attempts if a.get("kind") == "gen"]
            task["verification"] = {"verified": False, "pass_k": f"pass@{args.k}",
                                    "verifier_model": args.model, "k": args.k,
                                    "seeds": gen_seeds, "attempts": len(attempts), "fail_status": fail_status, "ts": time.time()}
            append_jsonl(unv_file, task)
            report["items"].append({"task_id": task["task_id"], "status":"FAIL", "fail_status": fail_status})

    report.update({"finished_at": time.time(), "total": total, "verified": okcnt})
    meta = ROOT / "meta" / "runs"; meta.mkdir(parents=True, exist_ok=True)
    (meta / f"verify_{args.lang}_{int(time.time())}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")

if __name__ == "__main__":
    main()
