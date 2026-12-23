"""Compare exact FP64 fields across widths and against the earlier scalar run."""
import csv
import hashlib
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
scratch = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/m5-bicg-wide")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else here
prior = here.parent / "m5-pro-bicg-batch"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def check(L, count):
    with (prior / f"L{L}.solutions.csv").open() as f:
        scalar = {int(r["rhs"]): r["solution_sha256"]
                  for r in csv.DictReader(f) if r["width"] == "1"}
    if sorted(scalar) != list(range(count // 2)):
        raise ValueError("missing scalar reference")
    baseline = {}
    rows = []
    for w in (count // 2, count):
        if "PASS original Chroma" not in (out / f"L{L}-w{w}.native.log").read_text():
            raise ValueError("native verification missing")
        for i in range(count):
            path = scratch / f"L{L}-w{w}.metal-bicgstab.rhs{i}.bin"
            if path.is_symlink() or path.stat().st_size != L**3 * 256 * 192:
                raise ValueError(path)
            result = digest(path)
            if w == count // 2:
                baseline[i] = result
            if result != baseline[i] or (i in scalar and result != scalar[i]):
                raise ValueError(f"solution differs at L={L}, width={w}, RHS={i}")
            rows.append([L, w, i, result, 1, 1 if i in scalar else ""])
    with (out / f"L{L}.solutions.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["L", "width", "rhs", "solution_sha256",
                         "identical_to_half_width", "identical_to_prior_scalar"])
        writer.writerows(rows)
    print(f"L={L} checked {len(rows)} fields, {count} pairs, {len(scalar)} scalar references",
          flush=True)


if __name__ == "__main__":
    for L, n in ((20, 16), (24, 8), (32, 4)):
        check(L, n)
