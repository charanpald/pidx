"""Build wheel/sdist and record SHA-256 digests; no publication or dependency fetching."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Build wheel/source artifacts locally and write their SHA-256 inventory without publishing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist"))
    args = parser.parse_args()
    output = args.output.resolve()
    subprocess.run(
        [sys.executable, "-m", "build", "--no-isolation", "--outdir", str(output)], check=True
    )
    lines = []
    for path in sorted(output.iterdir()):
        if path.suffix == ".whl" or path.name.endswith(".tar.gz"):
            value = hashlib.sha256(path.read_bytes()).hexdigest()
            lines.append(f"{value}  {path.name}")
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(output / "SHA256SUMS")


if __name__ == "__main__":
    main()
