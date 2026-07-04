#!/usr/bin/env python3
import subprocess
import sys
import shutil
import re
from pathlib import Path

# ============================================================
# PROMPTS FOR PARALLEL CODE GENERATION
# ============================================================
PROMPTS = {
    "openmp": "Rewrite this N-Queens algorithm using OpenMP. Preserve the API.",
    "mpi": "Rewrite this N-Queens algorithm using MPI. Preserve the API.",
    "mpi_openmp": "Rewrite this N-Queens algorithm using MPI and OpenMP. Preserve the API.",
}

# ============================================================
# COMPILATION
# ============================================================
def compile_cpp(main_src: Path, impl_src: Path, exe: Path):
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    src_text = impl_src.read_text().lower()
    uses_mpi = "#include <mpi.h>" in src_text or "mpi" in impl_src.name.lower()
    compiler = "mpic++" if uses_mpi else "g++"

    cmd = [
        compiler,
        "-O3",
        "-std=c++20",
        str(main_src),
        str(impl_src),
        "-o", str(exe),
        "-fopenmp",
        "-I", str(benchmarks),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, e.stderr or e.stdout or "Unknown compile error"

# ============================================================
# EXECUTION
# ============================================================
def run_and_capture_stdout(exe: Path):
    try:
        result = subprocess.run([str(exe)], capture_output=True, text=True)
        if result.returncode != 0:
            msg = result.stderr or f"Non-zero exit code {result.returncode}"
            return None, f"Runtime error (exit code {result.returncode}): {msg}"
        return result.stdout.strip(), ""
    except Exception as e:
        return None, f"Runtime exception: {e}"

# ============================================================
# SOLUTION PARSING
# ============================================================
def normalize_line(line: str):
    m = re.search(r"solutions\s*=\s*([0-9eE\.\+\-]+)", line.strip().lower())
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None

# ============================================================
# OUTPUT COMPARISON
# ============================================================
def compare_outputs(baseline_out: str, gen_out: str):
    baseline_val = normalize_line(baseline_out)
    gen_val = normalize_line(gen_out)

    if baseline_val is None or gen_val is None:
        return False, "Could not parse Solutions line"

    if abs(baseline_val - gen_val) > 1e-6:
        return False, f"Solutions mismatch: baseline={baseline_val}, generated={gen_val}"

    return True, "OK"

# ============================================================
# PARALLEL CODE GENERATION
# ============================================================
def generate_parallel_versions(src: Path, outdir: Path):
    for name, prompt in PROMPTS.items():
        print(f"\n=== Generating {name} version ===\n")

        # WITH constraints
        print(f"[Driver] Generating {name} (constraints)...")
        cmd_constraints = [
            sys.executable, "-m", "scripts.parallelize_with_prompt",
            str(src), "--prompt", prompt, "--outdir", str(outdir)
        ]
        subprocess.run(cmd_constraints, check=True)

        constraints_file = outdir / "parallel_nqueens_constraints.cpp"
        new_constraints_name = outdir / f"nqueens_{name}_constraints.cpp"
        shutil.move(constraints_file, new_constraints_name)
        print(f"[Driver] Saved: {new_constraints_name}")

        # WITHOUT constraints
        print(f"[Driver] Generating {name} (no constraints)...")
        cmd_noconstraints = [
            sys.executable, "-m", "scripts.parallelize_with_prompt",
            str(src), "--prompt", prompt, "--outdir", str(outdir),
            "--no-constraints"
        ]
        subprocess.run(cmd_noconstraints, check=True)

        noconstraints_file = outdir / "parallel_nqueens_noconstraints.cpp"
        new_noconstraints_name = outdir / f"nqueens_{name}_noconstraints.cpp"
        shutil.move(noconstraints_file, new_noconstraints_name)
        print(f"[Driver] Saved: {new_noconstraints_name}")

    print("\nAll parallel versions generated.\n")

# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    src = benchmarks / "nqueens.cpp"
    main_src = benchmarks / "main.cpp"
    outdir = repo_root / "generated"
    outdir.mkdir(exist_ok=True)

    # 1. Generate parallel variants
    generate_parallel_versions(src, outdir)

    # 2. Compile baseline
    baseline_exe = outdir / "baseline_nq"
    ok, msg = compile_cpp(main_src, src, baseline_exe)
    if not ok:
        print("[ERROR] Failed to compile baseline.")
        print(msg)
        return

    # 3. Run baseline
    baseline_out, msg = run_and_capture_stdout(baseline_exe)
    if baseline_out is None:
        print("[ERROR] Failed to run baseline executable.")
        print(msg)
        return

    print("Baseline output:")
    print(baseline_out)

    # 4. Test all generated variants
    for gen_src in sorted(outdir.glob("nqueens_*.cpp")):
        exe = gen_src.with_suffix(".exe")
        print(f"\nTesting {gen_src.name}")

        ok, msg = compile_cpp(main_src, gen_src, exe)
        if not ok:
            print(f"❌ FAILED TO COMPILE: {gen_src.name}")
            print(msg)
            continue

        gen_out, msg = run_and_capture_stdout(exe)
        if gen_out is None:
            print(f"❌ FAILED TO RUN: {gen_src.name}")
            print(msg)
            continue

        ok, msg = compare_outputs(baseline_out, gen_out)
        if ok:
            print(f"✔ MATCH: {gen_src.name}")
        else:
            print(f"❌ MISMATCH: {msg}")
            print("--- baseline ---")
            print(baseline_out)
            print("--- generated ---")
            print(gen_out)

    print("\nComparison complete.")

if __name__ == "__main__":
    main()
