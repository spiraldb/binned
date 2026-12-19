"""Merge the native and AVX2-only bench tables into one per-dataset summary (markdown on stdout).

usage: python3 summarize.py native.md v3.md
"""
import sys

PICK = [
    ("crate bmi2 (u64 + cast)", "native", "crate today"),
    ("BEST avx2", "v3", "BEST avx2 (AVX2-only build)"),
    ("BEST avx512", "native", "BEST avx512"),
]


def load(path):
    rows = {}
    for line in open(path):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[0] not in ("column", "---"):
            column, kernel, _lanes, ns, _gbs = cells
            rows[(column, kernel)] = float(ns)
    return rows


def main():
    builds = {"native": load(sys.argv[1]), "v3": load(sys.argv[2])}
    columns = list(dict.fromkeys(c for c, _ in builds["native"]))
    print("| column | " + " | ".join(label for _, _, label in PICK) + " | speed-up vs crate |")
    print("|---|" + "---:|" * (len(PICK) + 1))
    for column in columns:
        values = [builds[b].get((column, kernel)) for kernel, b, _ in PICK]
        cells = [f"{v:.3f}" if v is not None else "–" for v in values]
        present = [v for v in values[1:] if v is not None]
        gain = f"{values[0] / min(present):.2f}×" if values[0] and present else "–"
        print(f"| {column} | " + " | ".join(cells) + f" | {gain} |")


main()
