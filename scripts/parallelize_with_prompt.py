#!/usr/bin/env python3

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from openai import OpenAI
from src.llm.llm_interface import LLMInterface


def extract_constraints(llm: LLMInterface, header: str, source: str) -> str:
    constraint_prompt = f"""
Extract all constraints required for safe parallelization of this module.

Return JSON with fields:
- data_dependencies
- aliasing_constraints
- purity_requirements
- loop_independence
- reduction_constraints
- mpi_openmp_rules
- preconditions
- postconditions
- invariants
- memory_safety

===== HEADER =====
{header}

===== SOURCE =====
{source}
"""
    return llm.generate(constraint_prompt)


def main():
    parser = argparse.ArgumentParser(
        description="Parallelize a module using a custom prompt + optional constraint extraction."
    )

    parser.add_argument("source", help="Path to .cpp file")
    parser.add_argument("--prompt", help="Custom prompt text or path to .txt file")
    parser.add_argument(
        "--no-constraints",
        action="store_true",
        help="Skip constraint extraction and generate code directly."
    )
    parser.add_argument("--outdir", default="output", help="Output directory")

    args = parser.parse_args()

    cpp_path = Path(args.source)
    hpp_path = cpp_path.with_suffix(".hpp")

    if not cpp_path.exists():
        print(f"[ERROR] Missing source: {cpp_path}")
        return
    if not hpp_path.exists():
        print(f"[ERROR] Missing header: {hpp_path}")
        return

    # Load module
    header = hpp_path.read_text()
    source = cpp_path.read_text()

    # Load custom prompt (if no prompt, default to OpenMP)
    if args.prompt and Path(args.prompt).exists():
        prompt_text = Path(args.prompt).read_text()
    else:
        prompt_text = args.prompt or "Parallelize this module using OpenMP."

    """
    # Load API key
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    client = OpenAI(api_key=api_key)

    llm = LLMInterface(
        client=client,
        model="gpt-4o",
        system_prompt=(
            "You are a C++ parallelization expert. You will be given a C++ header file "
            "and a .cpp file. You will extract constraints for safe parallelization, "
            "then generate a parallelized version of the .cpp file according to the prompt "
            "and constraints. The header file, API, and main() must remain unchanged. "
            "Only generate the .cpp file with parallelization. Output only the .cpp file content, no markdown fences."
        )
    )
    """ 
    llm = LLMInterface(
        backend="ollama",
        client=None,
        model="qwen2.5-coder:7b",
        system_prompt=(
            "You are a C++ parallelization expert. You will be given a C++ header file "
            "and a .cpp file. You will extract constraints for safe parallelization, "
            "then generate a parallelized version of the .cpp file according to the prompt "
            "and constraints. The header file, API, and main() must remain unchanged. "
            "Only generate the .cpp file with parallelization. Output only the .cpp file content, no markdown fences."
        )
    )

    # === PASS 1: Extract constraints (optional) ===
    if args.no_constraints:
        print("[CustomPromptParallelizer] Skipping constraint extraction...")
        constraints = "No constraints extracted."
    else:
        """
        print("[CustomPromptParallelizer] Extracting constraints...")
        constraints = extract_constraints(llm, header, source)
        print("[CustomPromptParallelizer] Constraints extracted:")
        print(constraints)
        """
        constraints = "No constraints extracted."

    # === PASS 2: Generate parallel code using constraints ===
    full_prompt = f"""
CUSTOM PROMPT:
{prompt_text}

CONSTRAINTS FOR SAFE PARALLELIZATION:
{constraints}

===== HEADER =====
{header}

===== SOURCE =====
{source}
"""

    print("[CustomPromptParallelizer] Generating parallel code...")
    result = llm.generate(full_prompt)

    # Write output
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    suffix = "constraints" if not args.no_constraints else "noconstraints"
    outfile = outdir / f"parallel_{cpp_path.stem}_{suffix}.cpp"

    outfile.write_text(result)
    print(f"[CustomPromptParallelizer] Output written to {outfile}")



if __name__ == "__main__":
    main()
