# LLM-Assisted Parallelization Experiments

This repository is a research sandbox for evaluating whether a large language model (LLM) can transform serial C++ benchmarks into parallel implementations using OpenMP, MPI, or hybrid MPI+OpenMP. The project focuses on prompt-driven code transformation, automated correctness verification, and iterative refinement of generated code.

---

## Benchmarks

The repository currently includes two benchmarks, each representing a different parallelization challenge.

### Floyd–Warshall

A loop-based dynamic programming kernel used to evaluate:

- Loop-level OpenMP parallelization
- Nested loop transformations
- Dependency preservation
- MPI-based work partitioning

### N-Queens

A recursive backtracking benchmark used to evaluate:

- Task-based parallelism
- Recursive code restructuring
- Shared-state isolation
- Work distribution strategies

Both benchmarks begin from serial C++ implementations located under `src/benchmarks/`. The generated parallel implementations are compiled, executed, and validated against the serial baseline.

---

## Constraint Extraction

Constraint extraction is currently **LLM-driven** rather than based on static program analysis.

The model produces a structured set of constraints describing information such as:

- loop dependencies
- shared variables
- synchronization requirements
- potential parallelization opportunities

These constraints are incorporated into the generation prompt to guide code synthesis.

This component is intended as a placeholder for future deterministic analyses (for example, AST- or dependency-based extraction).

To disable this stage:

```bash
--no-constraints
```

---

## Pipeline

The current workflow is:

1. Read a serial C++ benchmark.
2. Optionally extract parallelization constraints.
3. Generate one or more parallel implementations.
4. Compile both serial and generated code.
5. Execute all implementations.
6. Compare outputs against the serial baseline.
7. Optionally invoke a refinement loop using compiler or runtime feedback.

---

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── results/
├── scripts/
│   ├── parallelize_with_prompt.py
│   ├── floyd_warshall.py
│   ├── compare_floyd_warshall.py
│   ├── nqueens_pipeline.py
│   ├── compare_nqueens.py
│   ├── pipeline.py
│   └── refinement_loop.py
└── src/
    ├── benchmarks/
    │   ├── floyd_warshall.cpp
    │   ├── floyd_warshall.hpp
    │   ├── nqueens.cpp
    │   ├── nqueens.hpp
    │   ├── fw_driver.cpp
    │   └── main.cpp
    └── llm/
        └── llm_interface.py
```

---

## Main Scripts

| Script | Purpose |
|---------|---------|
| `parallelize_with_prompt.py` | Core prompt-driven parallel code generator |
| `floyd_warshall.py` | Pipeline for the Floyd–Warshall benchmark |
| `nqueens_pipeline.py` | Pipeline for the N-Queens benchmark |
| `refinement_loop.py` | Iterative repair using compiler and runtime feedback |
| `compare_floyd_warshall.py` | Validates Floyd–Warshall output correctness |
| `compare_nqueens.py` | Validates N-Queens output correctness |

---

## Running Experiments

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file (or export an environment variable) containing your API key:

```text
OPENAI_API_KEY=your_api_key_here
```

### Floyd–Warshall

```bash
python scripts/floyd_warshall.py
```

### N-Queens

```bash
python scripts/nqueens_pipeline.py
```

### Refinement Loop

```bash
python scripts/refinement_loop.py
```

---

## Results

The `results/` directory contains saved experiment outputs and snapshots from previous runs.

Temporary build artifacts and generated source files are intentionally excluded from version control.

---

## Future Work

Planned improvements include:

- Deterministic AST-based constraint extraction
- Static dependency analysis
- Support for multi-file C++ projects
- Recursive project discovery instead of single benchmark files
- Additional benchmark suites
- Local LLM backends (e.g., Ollama)
- Expanded correctness and performance evaluation