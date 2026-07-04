#!/usr/bin/env python3
import subprocess
from pathlib import Path
import re

def compile_cpp(main_src: Path, impl_src: Path, exe: Path):
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    # Detect MPI usage
    src_text = impl_src.read_text().lower()
    uses_mpi = "#include <mpi.h>" in src_text or "mpi" in impl_src.name.lower()

    # Choose compiler
    compiler = "mpic++" if uses_mpi else "g++"

    cmd = [
        compiler,
        "-O3",
        "-std=c++20",
        str(main_src),        # driver
        str(impl_src),        # algorithm (baseline or generated)
        "-o", str(exe),
        "-fopenmp",           # safe for both g++ and mpic++
        "-I", str(benchmarks),
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, e.stderr or e.stdout or "Unknown compile error"



def run_and_capture_stdout(exe: Path):
    try:
        result = subprocess.run([str(exe)], capture_output=True, text=True)
        if result.returncode != 0:
            msg = result.stderr or f"Non-zero exit code {result.returncode}"
            return None, f"Runtime error (exit code {result.returncode}): {msg}"
        return result.stdout.strip(), ""
    except Exception as e:
        return None, f"Runtime exception: {e}"


def normalize_line(line: str):
    line = line.strip()
    m = re.search(r"checksum\s*=\s*([0-9eE\.\+\-]+)", line)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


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


def main():
    repo_root = Path(__file__).resolve().parents[1]
    benchmarks = repo_root / "src" / "benchmarks"

    main_src = benchmarks / "main.cpp"
    baseline_impl = benchmarks / "floyd_warshall.cpp"
    generated_dir = repo_root / "generated"

    # Compile baseline
    baseline_exe = generated_dir / "baseline_fw"
    ok, msg = compile_cpp(main_src, baseline_impl, baseline_exe)
    if not ok:
        print(f"[ERROR] Failed to compile baseline.")
        print(msg)
        return

    # Run baseline
    baseline_out, msg = run_and_capture_stdout(baseline_exe)
    if baseline_out is None:
        print("[ERROR] Failed to run baseline executable.")
        print(msg)
        return

    print("Baseline output:")
    print(baseline_out)

    # Test all generated variants
    for gen_src in sorted(generated_dir.glob("floyd_warshall_*.cpp")):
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
