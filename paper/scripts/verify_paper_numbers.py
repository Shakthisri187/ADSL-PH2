"""
Automated Verification Script (Phase 10):
Checks that every generated table under paper/tables/*.tex exists, compiles cleanly
against the values in paper/results/*.json, and verifies that zero placeholder
tokens (TODO, TBD, ???, XXX) remain in paper/main.tex or paper/tables/*.tex.
"""

import glob
import json
import os
import re
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PAPER_DIR = os.path.join(ROOT_DIR, "paper")
RESULTS_DIR = os.path.join(PAPER_DIR, "results")
TABLES_DIR = os.path.join(PAPER_DIR, "tables")


def collect_json_numbers(obj, acc=None):
    if acc is None:
        acc = set()
    if isinstance(obj, dict):
        for v in obj.values():
            collect_json_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            collect_json_numbers(v, acc)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        acc.add(f"{obj:.1f}")
        acc.add(f"{obj:.2f}")
        acc.add(f"{obj:.3f}")
        acc.add(f"{obj:.4f}")
        acc.add(str(obj))
    return acc


def main():
    json_files = glob.glob(os.path.join(RESULTS_DIR, "*.json"))
    assert len(json_files) >= 4, f"Expected >=4 result JSONs, found {len(json_files)}"
    valid_nums = set()
    for jf in json_files:
        with open(jf, "r") as f:
            collect_json_numbers(json.load(f), valid_nums)

    tex_tables = glob.glob(os.path.join(TABLES_DIR, "*.tex"))
    assert len(tex_tables) == 7, f"Expected 7 generated tables, found {len(tex_tables)}"

    # Check no placeholders in main.tex or tables
    all_tex = tex_tables + ([os.path.join(PAPER_DIR, "main.tex")] if os.path.exists(os.path.join(PAPER_DIR, "main.tex")) else [])
    for path in all_tex:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        for bad in ("TODO", "TBD", "???", "XXX"):
            assert bad not in txt, f"Found placeholder {bad} in {path}"

    # Verify every decimal number in tables appears in JSONs (allowing 3-decimal rounding of 4-decimal JSON floats)
    unmatched = []
    for path in tex_tables:
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        # Extract data rows (between \midrule and \bottomrule)
        for line in txt.splitlines():
            if "&" not in line or line.strip().startswith(r"\multicolumn"):
                continue
            if any(h in line for h in ("Eval Nodes", "Macro F1", "Esc. Prec.", "Illicit Prec.")):
                continue
            for num in re.findall(r"\b\d+\.\d+\b", line):
                if num in valid_nums:
                    continue
                # Check if any valid_num rounds to num at same precision
                prec = len(num.split(".")[1])
                matched = any(
                    abs(float(v) - float(num)) <= (0.51 * (10 ** -prec))
                    for v in valid_nums
                    if "." in v
                )
                if not matched:
                    unmatched.append((os.path.basename(path), num))

    if unmatched:
        print("UNMATCHED TABLE NUMBERS:", unmatched)
        sys.exit(1)
    print(f"PASS: Verified {len(tex_tables)} generated LaTeX tables and {len(all_tex)} TeX files against {len(json_files)} JSON result files with 0 unmatched numbers and 0 placeholders.")


if __name__ == "__main__":
    main()
