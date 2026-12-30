"""Manifest builder/verifier and repository hygiene checker for PC-845."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import refuse_optimized

refuse_optimized()

REPO = Path(__file__).resolve().parent.parent

LEAK_PATTERNS = [
    "".join(["/ps", "cratch/"]),
    "".join(["/global/", "homes/"]),
    "".join(["/global/", "cfs/"]),
    r"\b" + "".join(["xhu", "ang6"]) + r"\b",
    "".join(["answer_", "keys/"]),
    "".join(["log", "in0"]) + r"\d",
    "".join(["gh", "p_"]) + r"[A-Za-z0-9]{20,}",
    "".join(["github_", "pat_"]) + r"[A-Za-z0-9_]{20,}",
    "".join(["s", "k-"]) + r"[A-Za-z0-9]{20,}",
]

FORBIDDEN_EXTS = {".pdf", ".tex", ".pyc", ".pyo", ".so", ".o", ".a"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_files() -> list[Path]:
    out = []
    for p in sorted(REPO.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_file() and p.name != "manifest.json" and p.name != "emhd_cpp_crosscheck":
            out.append(p)
    return out


def check_balanced_math(text: str, label: str) -> list[str]:
    issues = []
    # Strip fenced code blocks and inline backticks before checking $ / $$
    cleaned = re.sub(r"```.*?```", "", text, flags=re.S)
    cleaned = re.sub(r"`[^`\n]*`", "", cleaned)
    # Count $$ delimiters
    dd_count = len(re.findall(r"(?<!\\)\$\$", cleaned))
    if dd_count % 2 != 0:
        issues.append(f"{label}: unbalanced $$ count ({dd_count})")
    # Remove $$ blocks and count remaining unescaped $
    no_dd = re.sub(r"(?<!\\)\$\$.*?(?<!\\)\$\$", "", cleaned, flags=re.S)
    single_count = len(re.findall(r"(?<!\\)\$", no_dd))
    if single_count % 2 != 0:
        issues.append(f"{label}: unbalanced single $ count ({single_count})")
    if re.search(r">\s*```math", text):
        issues.append(f"{label}: forbidden '> ```math' blockquote")
    return issues


def build_manifest() -> None:
    files = {}
    for p in tracked_files():
        rel = str(p.relative_to(REPO))
        # Exclude tamper_report.json and hygiene_report.json? Keep manifest deterministic over outputs too!
        if rel in ("data/tamper_report.json", "data/hygiene_report.json", "data/cpp_crosscheck.json"):
            continue
        files[rel] = sha256_file(p)
    manifest = {"schema": "pc845-manifest/1", "count": len(files), "files": files}
    (REPO / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"MANIFEST BUILT: {len(files)} files")


def verify_all(issue_body: Path | None) -> None:
    # 1. PYC_COUNT & forbidden extensions
    pyc_files = [p for p in REPO.rglob("*") if ".git" not in p.parts and (p.suffix in (".pyc", ".pyo") or "__pycache__" in p.parts)]
    bad_ext = [str(p.relative_to(REPO)) for p in REPO.rglob("*") if ".git" not in p.parts and p.is_file() and p.suffix.lower() in FORBIDDEN_EXTS]

    # 2. Leak scan across all text files (excluding .git and compiled binary)
    leak_hits = []
    for p in tracked_files():
        if p.suffix.lower() in (".png", ".jpg", ".gz", ".bin"):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for pat in LEAK_PATTERNS:
            for m in re.finditer(pat, txt):
                leak_hits.append(f"{p.relative_to(REPO)}: {pat} -> {m.group(0)}")

    # 3. Math balance on markdown files
    math_issues = []
    for md in (REPO / "README.md", REPO / "proof.md", REPO / "log.md"):
        if md.is_file():
            math_issues.extend(check_balanced_math(md.read_text(encoding="utf-8"), md.name))

    # 4. Issue body checks (optional)
    issue_issues = []
    if issue_body and issue_body.is_file():
        ib = issue_body.read_text(encoding="utf-8")
        math_issues.extend(check_balanced_math(ib, issue_body.name))
        h3 = re.findall(r"^### .*", ib, flags=re.M)
        if len(h3) != 18:
            issue_issues.append(f"Expected 18 '### ' headers, got {len(h3)}: {h3}")
        nested = re.findall(r"^#### .*", ib, flags=re.M)
        if nested:
            issue_issues.append(f"Nested #### headers found: {nested}")
        # Check leak scan on issue body too
        for pat in LEAK_PATTERNS:
            for m in re.finditer(pat, ib):
                leak_hits.append(f"{issue_body.name}: {pat} -> {m.group(0)}")

    # 5. Manifest verification
    mf = json.loads((REPO / "manifest.json").read_text(encoding="utf-8"))
    mf_mismatches = []
    for rel, expected in mf["files"].items():
        p = REPO / rel
        if not p.is_file():
            mf_mismatches.append(f"missing: {rel}")
        else:
            got = sha256_file(p)
            if got != expected:
                mf_mismatches.append(f"mismatch: {rel} ({got} != {expected})")

    ok = (not pyc_files) and (not bad_ext) and (not leak_hits) and (not math_issues) and (not issue_issues) and (not mf_mismatches)
    report = {
        "PYC_COUNT": len(pyc_files),
        "FORBIDDEN_EXT_COUNT": len(bad_ext),
        "FORBIDDEN_EXT": bad_ext,
        "LEAK_HITS": len(leak_hits),
        "LEAK_DETAILS": leak_hits,
        "MATH_ISSUES": math_issues,
        "ISSUE_ISSUES": issue_issues,
        "MANIFEST_COUNT": len(mf["files"]),
        "MANIFEST_MISMATCHES": mf_mismatches,
        "OK": ok,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if not ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-manifest", action="store_true")
    ap.add_argument("--issue-body", type=Path, default=None)
    args = ap.parse_args()
    if args.build_manifest:
        build_manifest()
    else:
        verify_all(args.issue_body)


if __name__ == "__main__":
    main()
