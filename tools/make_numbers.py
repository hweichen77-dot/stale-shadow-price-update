import argparse
import csv
import json
import re
import sys
from pathlib import Path


def lookup(data, key):
    parts = key if isinstance(key, list) else key.split(".")
    node = data
    for part in parts:
        if isinstance(node, list):
            node = node[int(part)]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            raise KeyError(f"missing key part {part!r} in {parts}")
    return node


def render(value, spec):
    if isinstance(value, str) and not spec.get("fmt"):
        return value
    value = float(value) * float(spec.get("scale", 1))
    if spec.get("abs"):
        value = abs(value)
    text = spec.get("fmt", "{:.2f}").format(abs(value))
    if spec.get("thousands") and "." not in text and len(text) > 3:
        text = f"{int(text):,}".replace(",", "{,}")
    return f"$-${text}" if value < 0 and not spec.get("abs") else text


def writes_key(source, name):
    pattern = rf"""(["']{re.escape(name)}["']\s*:|\[\s*["']{re.escape(name)}["']\s*\]\s*=[^=]|f["'][^"']*{re.escape(name)}["']\s*:)"""
    return re.search(pattern, source) is not None


def producer_warnings(spec, base, items):
    dirs = [base / d for d in spec.get("code_dirs", [])]
    if not dirs:
        return []
    sources = [f.read_text(errors="ignore") for d in dirs for f in d.rglob("*.py")]
    warnings = []
    for item in items:
        parts = item["key"] if isinstance(item["key"], list) else item["key"].split(".")
        name = next((str(x) for x in parts if not str(x).isdigit()), None)
        if name and not any(writes_key(src, name) for src in sources):
            warnings.append(f"{item['name']}: no script under code_dirs writes key {name!r} ({item['file']})")
    return warnings


def main():
    ap = argparse.ArgumentParser(description="Generate LaTeX number macros from results files.")
    ap.add_argument("spec", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    base = (args.spec.parent / spec.get("base", ".")).resolve()
    cache, lines, ledger, errors = {}, [], [], []
    seen = set()
    for item in spec["numbers"]:
        name = item["name"]
        if not re.fullmatch(r"[A-Za-z]+", name):
            errors.append(f"{name}: macro names must be letters only")
            continue
        if name in seen:
            errors.append(f"{name}: defined twice")
            continue
        seen.add(name)
        path = (base / item["file"]).resolve()
        try:
            if path not in cache:
                cache[path] = json.loads(path.read_text())
            raw = lookup(cache[path], item["key"])
            text = render(raw, item)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            continue
        lines.append(f"\\newcommand{{\\{name}}}{{{text}}}")
        ledger.append({"name": name, "text": text, "raw": raw, "file": item["file"],
                       "key": ".".join(item["key"]) if isinstance(item["key"], list) else item["key"],
                       "claim": item.get("claim", "")})
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)
    for warning in producer_warnings(spec, base, [i for i in spec["numbers"] if i["name"] in seen]):
        print(f"WARN  {warning}", file=sys.stderr)
    out = (args.spec.parent / spec.get("output", "numbers.tex"))
    out.write_text("\n".join(lines) + "\n")
    with open(out.with_suffix(".ledger.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["name", "text", "raw", "file", "key", "claim"])
        writer.writeheader()
        writer.writerows(ledger)
    print(f"wrote {len(lines)} macros to {out}")


if __name__ == "__main__":
    main()
