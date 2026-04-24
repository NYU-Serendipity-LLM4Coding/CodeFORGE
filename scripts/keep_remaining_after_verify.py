# scripts/keep_remaining_after_verify.py
import argparse
import json
import pathlib


def load_jsonl(path):
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def identity_keys(item):
    return {str(v) for v in (item.get("task_id"), item.get("fp")) if v}


def main():
    ap = argparse.ArgumentParser(
        description="Remove tasks that already exist in benchmark or unverified pools."
    )
    ap.add_argument("--lang", required=True)
    ap.add_argument("--incoming", required=True)
    ap.add_argument("--benchmark", default="benchmark")
    ap.add_argument("--unverified", default="data/unverified")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seen = set()
    sources = [
        pathlib.Path(args.benchmark) / f"{args.lang}.jsonl",
        pathlib.Path(args.unverified) / f"{args.lang}.jsonl",
    ]
    for path in sources:
        if not path.exists():
            continue
        for item in load_jsonl(path):
            seen.update(identity_keys(item))

    remaining = []
    for item in load_jsonl(args.incoming):
        if identity_keys(item).isdisjoint(seen):
            remaining.append(item)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in remaining) + "\n",
        "utf-8",
    )
    print(f"remaining {len(remaining)} -> {args.out}")


if __name__ == "__main__":
    main()
