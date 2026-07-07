#!/usr/bin/env python3
import subprocess
import sys
import shutil
import re
from pathlib import Path

BASE_PROMPT = "Rewrite this N-Queens algorithm using OpenMP. Preserve the API."
REFINE_PROMPT = "Fix the errors in the following N-Queens code while preserving the API and semantics:\n\n"
MAX_ITERS = 6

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

def compare_outputs(baseline_out: str, gen_out: str):
    baseline_val = normalize_line(baseline_out)
    gen_val = normalize_line(gen_out)

    if baseline_val is None or gen_val is None:
        return False, "Could not parse Solutions line"

    if abs(baseline_val - gen_val) > 1e-6:
        return False, f"Solutions mismatch: baseline={baseline_val}, generated={gen_val}"

    return True, "OK"

# ============================================================
# MODEL CALL
# ============================================================
def call_model(src: Path, prompt: str, outdir: Path, tag: str):
    cmd = [
        sys.executable,
        "-m",
        "scripts.parallelize_with_prompt",
        str(src),
        "--prompt",
        prompt,
        "--outdir",
        str(outdir),
        "--no-constraints",
    ]

    subprocess.run(cmd, check=True)

    gen_file = outdir / "parallel_nqueens_noconstraints.cpp"
    new_name = outdir / f"nqueens_refined_{tag}.cpp"
    shutil.move(gen_file, new_name)
    return new_name

# ============================================================
# MAIN REFINEMENT LOOP
# ============================================================
def main():
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    src = benchmarks / "nqueens.cpp"
    main_src = benchmarks / "main.cpp"
    outdir = repo_root / "generated"
    outdir.mkdir(exist_ok=True)

    # Compile baseline
    baseline_exe = outdir / "baseline_nq"
    ok, msg = compile_cpp(main_src, src, baseline_exe)
    if not ok:
        print("[ERROR] Failed to compile baseline.")
        print(msg)
        return

    baseline_out, msg = run_and_capture_stdout(baseline_exe)
    if baseline_out is None:
        print("[ERROR] Failed to run baseline executable.")
        print(msg)
        return

    print("Baseline output:")
    print(baseline_out)

    # Start refinement loop (iteration 1 = initial generation)
    prompt = BASE_PROMPT

    print("\n=== Starting refinement loop ===\n")

    for iteration in range(1, MAX_ITERS + 1):
        print(f"\n--- Iteration {iteration} ---")

        tag = "initial" if iteration == 1 else f"iter{iteration}"
        gen_src = call_model(src, prompt, outdir, tag)
        exe = gen_src.with_suffix(".exe")

        ok, msg = compile_cpp(main_src, gen_src, exe)
        if not ok:
            print("[ERROR] Compilation failed.")
            print(msg)
            prompt = REFINE_PROMPT + msg
            continue

        gen_out, msg = run_and_capture_stdout(exe)
        if gen_out is None:
            print("[ERROR] Runtime failed.")
            print(msg)
            prompt = REFINE_PROMPT + msg
            continue

        ok, msg = compare_outputs(baseline_out, gen_out)
        if ok:
            print("✔ SUCCESS: Output matches baseline.")
            print(f"Final file: {gen_src}")
            return
        else:
            print("❌ MISMATCH:", msg)
            print("--- baseline ---")
            print(baseline_out)
            print("--- generated ---")
            print(gen_out)
            prompt = REFINE_PROMPT + msg

    print("\nReached max iterations without success.")

if __name__ == "__main__":
    main()
