# scripts/openrouter_ab.py
import os, sys, json, time, urllib.request, random
from utils import sanitize_code, eval_code_on_tests
from utils import ROOT
import argparse

API = "https://openrouter.ai/api/v1/chat/completions"
KEY = os.environ.get("OPENROUTER_API_KEY")

def chat(model, messages):
    body = json.dumps({"model": model, "messages": messages}).encode()
    req = urllib.request.Request(API, data=body, method="POST",
        headers={"Content-Type":"application/json","Authorization":f"Bearer {KEY}",
                 "HTTP-Referer":"http://localhost","X-Title":"llm-coding-bench"})
    with urllib.request.urlopen(req, timeout=90) as r:
        j = json.loads(r.read().decode())
    return j["choices"][0]["message"]["content"]

def gen_solution(model, lang, instruction):
    if lang == "Lisp":
        sp = (
            "You are a Common Lisp expert. "
            "Write a single-file program that can be run with `sbcl --script file.lisp`. "
            "Use only standard Common Lisp; do NOT use Quicklisp, external libraries, or asdf systems. "
            "The program must read from standard input (using READ or READ-LINE) and write ONLY the required output to standard output, "
            "with no extra prompts or explanations. No comments, no markdown."
        )
    elif lang == "OCaml":
        sp = (
            "You are an OCaml expert. "
            "Write a single-file OCaml program that can be run with `ocaml file.ml`. "
            "The program must read from standard input (e.g. using `read_line ()` or `input_line stdin`) "
            "and print ONLY the required outputs using `print_endline` or `Printf.printf`, "
            "with no extra prompts, debug prints, comments, or markdown."
        )
    elif lang == "D":
        sp = (
            "You are a D language expert. "
            "Write a single-file D program with a `void main()` entry point. "
            "Use `import std.stdio;` and read input via `readln()` from stdin, "
            "then print ONLY the required outputs using `writeln(...)`. "
            "Do not print any extra prompts, debug information, comments, or markdown."
        )
    elif lang == "Tcl":
        sp = (
            "You are a Tcl expert. "
            "Write a single-file Tcl script runnable with `tclsh file.tcl`. "
            "The program must read from standard input (e.g., `set data [read stdin]`) "
            "and parse tokens consistently (e.g., `set tok [split $data]`). "
            "Print ONLY the required output to standard output (use `puts -nonewline` or `puts`), "
            "with no extra prompts, debug prints, comments, or markdown."
       )
    elif lang == "REXX":
        sp = (
            "You are a REXX expert (Regina REXX on Linux). "
            "Write a single-file REXX program runnable with `rexx file.rexx` (or `regina file.rexx`). "
            "Start the file with `/* REXX */`. "
            "Read all input from stdin (e.g., `do while lines() > 0; s = linein(); ...; end`) "
            "and parse tokens reliably (e.g., accumulate into one string and normalize spaces). "
            "Output ONLY the required answer using `say` (or `call charout`) with no extra text, "
            "no prompts, no extra comments (aside from the required header), and no markdown."
        )
    else:
        sp = f"You are a {lang} expert. Return ONLY executable {lang} code that reads from stdin and prints to stdout. No comments, no markdown."
    code = chat(model, [{"role":"system","content":sp},{"role":"user","content":instruction}])
    return sanitize_code(code)

def gen_tests(model, lang, instruction, min_cases=8):
    import json

    def try_parse_tests(text: str):
        """Best-effort extraction of a valid JSON array of tests from model output."""
        # 1) Direct parse.
        try:
            arr = json.loads(text)
            if isinstance(arr, list) and all(
                isinstance(x, dict) and "input" in x and "output" in x for x in arr
            ):
                return arr
        except Exception:
            pass

        stripped = text.strip()

        # 2) Handle ```json ... ``` or generic fenced code blocks.
        if stripped.startswith("```"):
            first_nl = stripped.find("\n")
            inner = stripped[3:] if first_nl == -1 else stripped[first_nl + 1 :]
            end_idx = inner.rfind("```")
            if end_idx != -1:
                inner = inner[:end_idx]
            try:
                arr = json.loads(inner)
                if isinstance(arr, list) and all(
                    isinstance(x, dict) and "input" in x and "output" in x for x in arr
                ):
                    return arr
            except Exception:
                pass

        # 3) Fall back to the outermost [ ... ] slice.
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            candidate = text[start : end + 1]
            try:
                arr = json.loads(candidate)
                if isinstance(arr, list) and all(
                    isinstance(x, dict) and "input" in x and "output" in x for x in arr
                ):
                    return arr
            except Exception:
                pass

        return None

    sp = (
        f"You are a senior QA for {lang}. "
        "Return ONLY a JSON array of I/O tests.\n"
        "Each item must be an object with exactly two keys: 'input' and 'output'.\n"
        "The user message describes the problem and the input format.\n\n"
        "Requirements:\n"
        f"- Provide at least {min_cases} diverse test cases, including edge cases.\n"
        "- 'input' is the exact text sent to stdin (may contain '\\n').\n"
        "- 'output' is the exact text printed to stdout by a correct solution.\n"
        "- Use ONE CONSISTENT input layout across all tests that matches the problem description.\n"
        "  For example, if the problem says 'read n then n integers', then in EVERY test:\n"
        "    * put n alone on the first line, and\n"
        "    * put the n integers on the next line.\n"
        "- Do NOT mix different layouts for the same information "
        "(e.g. sometimes all integers on one line, sometimes one per line).\n"
        "- Do not add leading/trailing blank lines. End each input and output with a single newline.\n"
        "- Output must be valid JSON only (no comments, no markdown).\n"
    )

    # First attempt with the regular QA prompt.
    t = chat(
        model,
        [
            {"role": "system", "content": sp},
            {"role": "user", "content": instruction},
        ],
    )

    for attempt in range(3):
        arr = try_parse_tests(t)
        if arr is not None:
            # Optionally ask for another round if the count is still too small.
            if len(arr) < min_cases:
                t = chat(
                    model,
                    [
                        {"role": "system", "content": sp},
                        {"role": "user", "content": instruction},
                    ],
                )
                continue
            return arr

        # If parsing still fails, switch to a stricter JSON-only prompt.
        t = chat(
            model,
            [
                {
                    "role": "system",
                    "content": (
                        "Return ONLY valid JSON for an array of I/O tests like "
                        '[{"input":"...","output":"..."}]. '
                        "No code fences, no markdown, no explanation text."
                    ),
                },
                {"role": "user", "content": instruction},
            ],
        )

    raise RuntimeError("Test generation failed (JSON)")

def augment_tests_with_oracle(lang, code, tests, target=10):
    # If we have too few tests, synthesize more inputs in a similar style.
    if len(tests) >= target: return tests
    # Simple heuristic: sample the input style from existing examples.
    def synth_like(s):
        if "\n" in s.strip(): return s  # Preserve multiline shapes.
        if any(c in s for c in [",",";"]):  # CSV-like input.
            k = max(3, min(20, len(s.split(","))+random.randint(-1,3)))
            arr = [str(random.randint(-1000,1000)) for _ in range(k)]
            sep = random.choice([",", ", ", " , "])
            return sep.join(arr)+"\n"
        if len(s.split())>2:  # Several space-separated integers.
            k = max(3, min(15, len(s.split())+random.randint(-1,3)))
            arr = [str(random.randint(-10**6,10**6)) for _ in range(k)]
            return " ".join(arr)+"\n"
        # Single integer or single-line text.
        if s.strip().isdigit():
            return f"{random.randint(0,10**6)}\n"
        # Generic text line.
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ  ,;:_-0123456789"
        L = random.randint(0,60)
        return "".join(random.choice(letters) for _ in range(L))+"\n"

    seen = set((t["input"], t["output"]) for t in tests)
    tries = 0
    while len(tests) < target and tries < 200:
        tries += 1
        base = random.choice(tests)["input"]
        inp = synth_like(base)
        r = eval_code_on_tests(lang, code, [{"input":inp, "output":""}], timeout=5)
        if r["ok"]:  # We still need the actual output, so fall through to a direct run.
            pass
        # Run once directly to capture stdout.
        from utils import LANG, _run
        cfg = LANG[lang]
        import tempfile, pathlib
        oracle_tmp = ROOT / ".tmp_oracle"
        oracle_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=oracle_tmp) as tdir:
            tdir = pathlib.Path(tdir)
            src = tdir / f"Main{cfg['ext'] if lang!='Ada' else '.adb'}"
            exe = tdir / "prog"
            src.write_text(code, encoding="utf-8")
            if cfg["compile"]:
                rc, out, err = _run(cfg["compile"].format(src=str(src), exe=str(exe)), timeout=20, cwd=tdir)
                if rc!=0: continue
            rc, out, err = _run(cfg["run"].format(src=str(src), exe=str(exe)), inp=inp, timeout=5, cwd=tdir)
            if rc==0:
                item = (inp, out.strip())
                if item not in seen:
                    tests.append({"input": inp, "output": out.strip()})
                    seen.add(item)
    return tests

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lang")
    ap.add_argument("difficulty")
    ap.add_argument("modelA")
    ap.add_argument("modelB")
    ap.add_argument("instruction", nargs="+")
    ap.add_argument("--min_cases", type=int, default=12)
    ap.add_argument("--target_cases", type=int, default=12)
    args = ap.parse_args()

    if not KEY:
        print("Set OPENROUTER_API_KEY first.", file=sys.stderr); sys.exit(2)

    lang, diff = args.lang, args.difficulty
    modelA, modelB = args.modelA, args.modelB
    instruction = " ".join(args.instruction)

    sol = gen_solution(modelA, lang, instruction)
    tests = gen_tests(modelB, lang, instruction, min_cases=args.min_cases)
    tests = augment_tests_with_oracle(lang, sol, tests, target=args.target_cases)

    item = {"task_id": f"{lang}/auto", "language": lang, "difficulty": diff,
            "instruction": instruction, "prompt": instruction, "mode": "io",
            "canonical_solution": sol, "tests": tests, "raw_generation":[]}
    print(json.dumps(item, ensure_ascii=False))
