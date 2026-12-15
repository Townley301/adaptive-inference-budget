"""Recompute the three comparisons offline without modifying checked-in results."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import chart
import mix
import same_cap
import token_compare

BASE = Path(__file__).resolve().parent


def digest(path):
    # The bundled files are UTF-8 text. Accept Git's native checkout line endings.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def files(folder):
    return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()}


def main():
    if sys.flags.optimize:
        raise RuntimeError("Run without -O to enable budget checks")
    for line in (BASE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        if digest(BASE / name) != checksum:
            raise ValueError(f"Checksum mismatch in {name}")

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        shutil.copytree(BASE / "data", root / "data")
        same_cap.run(root)
        mix.main(root)
        token_compare.run(root)
        chart.render(root)
        generated = files(root / "results")
        if generated != files(BASE / "results"):
            raise ValueError("Unexpected or missing result files")
        for name in sorted(generated):
            if digest(root / "results" / name) != digest(BASE / "results" / name):
                raise ValueError(f"Reproduction mismatch in {name}")

    subprocess.run(
        [sys.executable, "-B", str(BASE / "audit_token.py"), str(BASE.parent / "results")],
        check=True,
    )
    print(f"PASS: all {len(generated)} result files reproduced without model calls.")


if __name__ == "__main__":
    main()
