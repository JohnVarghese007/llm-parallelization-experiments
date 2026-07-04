#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path
import shutil

PROMPTS = {
    "openmp": (
        "Rewrite this Floyd–Warshall algorithm using OpenMP. Preserve the API."
    ),
    "mpi": (
        "Rewrite this Floyd–Warshall algorithm using MPI. Preserve the API."
    ),
    "mpi_openmp": (
        "Rewrite this Floyd–Warshall algorithm using MPI and OpenMP. Preserve the API."
    ),
}

def main():
    repo_root = Path(__file__).resolve().parents[1]
    src = repo_root / "src" / "benchmarks" / "floyd_warshall.cpp"

    if not src.exists():
        print(f"Source file not found: {src}")
        sys.exit(1)

    outdir = repo_root / "generated"
    outdir.mkdir(exist_ok=True)

    for name, prompt in PROMPTS.items():
        print(f"\n=== Generating {name} version ===\n")

        # ------------------------------------------------------------
        # 1. Generate WITH constraints
        # ------------------------------------------------------------
        print(f"[Driver] Generating {name} (constraints)...")

        cmd_constraints = [
            sys.executable,
            "-m",
            "scripts.parallelize_with_prompt",
            str(src),
            "--prompt",
            prompt,
            "--outdir",
            str(outdir)
        ]

        subprocess.run(cmd_constraints, check=True)

        constraints_file = outdir / "parallel_floyd_warshall_constraints.cpp"
        if not constraints_file.exists():
            print(f"[ERROR] Expected output not found: {constraints_file}")
            sys.exit(1)

        new_constraints_name = outdir / f"floyd_warshall_{name}_constraints.cpp"
        shutil.move(constraints_file, new_constraints_name)
        print(f"[Driver] Saved: {new_constraints_name}")

        # ------------------------------------------------------------
        # 2. Generate WITHOUT constraints
        # ------------------------------------------------------------
        print(f"[Driver] Generating {name} (no constraints)...")

        cmd_noconstraints = [
            sys.executable,
            "-m",
            "scripts.parallelize_with_prompt",
            str(src),
            "--prompt",
            prompt,
            "--outdir",
            str(outdir),
            "--no-constraints"
        ]

        subprocess.run(cmd_noconstraints, check=True)

        noconstraints_file = outdir / "parallel_floyd_warshall_noconstraints.cpp"
        if not noconstraints_file.exists():
            print(f"[ERROR] Expected output not found: {noconstraints_file}")
            sys.exit(1)

        new_noconstraints_name = outdir / f"floyd_warshall_{name}_noconstraints.cpp"
        shutil.move(noconstraints_file, new_noconstraints_name)
        print(f"[Driver] Saved: {new_noconstraints_name}")

    print("\nAll parallel versions generated.\n")

if __name__ == "__main__":
    main()
