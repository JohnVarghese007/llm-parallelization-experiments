#!/usr/bin/env python3
import subprocess
import sys
import shutil
import re
from pathlib import Path

BASE_PROMPT = "Rewrite this Floyd–Warshall algorithm using OpenMP. Preserve the API."
REFINE_PROMPT = "Fix the errors in the following code while preserving the API and semantics:\n\n"
MAX_ITERS = 6

# ============================================================
# COMPILATION (same as pipeline.py)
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
# CHECKSUM NORMALIZATION
# ============================================================
def normalize_line(line: str):
    m = re.search(r"checksum\s*=\s*([0-9eE\.\+\-]+)", line.strip())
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
    baseline_lines = baseline_out.splitlines()
    gen_lines = gen_out.splitlines()

    if len(baseline_lines) != len(gen_lines):
        return False, f"Line count mismatch: baseline={len(baseline_lines)}, generated={len(gen_lines)}"

    for i, (b, g) in enumerate(zip(baseline_lines, gen_lines), start=1):
        b_norm = normalize_line(b)
        g_norm = normalize_line(g)

        if b_norm is None or g_norm is None:
            return False, f"Could not parse checksum on line {i}"

        if abs(b_norm - g_norm) > 1e-6:
            return False, f"Checksum mismatch on line {i}: baseline={b_norm}, generated={g_norm}"

    return True, "OK"

# ============================================================
# MODEL CALL (single-file generation)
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
        "--no-constraints"
    ]

    subprocess.run(cmd, check=True)

    gen_file = outdir / "parallel_floyd_warshall_noconstraints.cpp"
    new_name = outdir / f"fw_refined_{tag}.cpp"
    shutil.move(gen_file, new_name)
    return new_name

# ============================================================
# MAIN REFINEMENT PIPELINE (matches pipeline.py order)
# ============================================================
def main():
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    src = benchmarks / "floyd_warshall.cpp"
    main_src = benchmarks / "main.cpp"
    outdir = repo_root / "generated"
    outdir.mkdir(exist_ok=True)

    # ------------------------------------------------------------
    # 1. Generate ONE parallel version (like pipeline.py step 1)
    # ------------------------------------------------------------
    print("\n=== Generating initial parallel version ===\n")
    gen_src = call_model(src, BASE_PROMPT, outdir, "initial")

    # ------------------------------------------------------------
    # 2. Compile baseline
    # ------------------------------------------------------------
    baseline_exe = outdir / "baseline_fw"
    ok, msg = compile_cpp(main_src, src, baseline_exe)
    if not ok:
        print("[ERROR] Failed to compile baseline.")
        print(msg)
        return

    # ------------------------------------------------------------
    # 3. Run baseline
    # ------------------------------------------------------------
    baseline_out, msg = run_and_capture_stdout(baseline_exe)
    if baseline_out is None:
        print("[ERROR] Failed to run baseline executable.")
        print(msg)
        return

    print("Baseline output:")
    print(baseline_out)

    # ------------------------------------------------------------
    # 4. Test initial generated version (like pipeline.py step 4)
    # ------------------------------------------------------------
    print(f"\nTesting initial generated version: {gen_src.name}")
    exe = gen_src.with_suffix(".exe")

    ok, msg = compile_cpp(main_src, gen_src, exe)
    if ok:
        gen_out, msg = run_and_capture_stdout(exe)
        if gen_out is not None:
            ok, msg = compare_outputs(baseline_out, gen_out)
            if ok:
                print("✔ Initial version matches baseline.")
                return
            else:
                print("❌ Initial version mismatch:", msg)
        else:
            print("❌ Initial version runtime error:", msg)
    else:
        print("❌ Initial version compile error:", msg)

    # ------------------------------------------------------------
    # 5. Enter refinement loop
    # ------------------------------------------------------------
    print("\n=== Entering refinement loop ===\n")
    prompt = REFINE_PROMPT + msg

    for iteration in range(1, MAX_ITERS + 1):
        print(f"\n--- Iteration {iteration} ---")

        gen_src = call_model(src, prompt, outdir, f"iter{iteration}")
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
            prompt = REFINE_PROMPT + msg

    print("\nReached max iterations without success.")

if __name__ == "__main__":
    main()
