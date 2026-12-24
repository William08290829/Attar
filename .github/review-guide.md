# Attar review guide (AI review)

Write in **concise, plain English**: short sentences, no filler. The review only runs after CI (`ruff check .` and
the CPU unit tests) passed, so do not repeat what those check: lint errors, failing tests. Do not comment on
formatting or naming unless it causes a bug.

Attar is a public Python package (PyPI `attar`, zoo on the Hugging Face Hub). It loads placement and floorplanning
benchmarks as PyTorch tensors, measures them exactly as OpenROAD / OpenSTA do (`attar.eval`), and ships engines that
change them (`attar.algo`). `docs/concepts.md` (included below) describes the objects.

A PR is judged on three rules. A clear breach of any of them is HIGH and means DO_NOT_MERGE.

## 1. Clean code

- No dead code, commented-out code, debug prints, leftover experiment scripts or scratch files, unused parameters or
  imports, copies of a helper that already exists in the package (say which one).
- New behavior comes with a test in `tests/`; a test that needs a zoo design adds it to `tests/ci_designs.txt`.
- Public API changes update `docs/api.md` (and `docs/features.md` when a feature is added); user-visible changes get a
  `CHANGELOG.md` entry. The version lives only in `attar/__init__.py`.
- Numbers quoted in `README*.md`, `docs/overview.md` and `docs/features.md` come from `docs/validation/`: a changed
  number needs the validation page that measured it.
- CI has no GPU: a PR that changes CUDA or Triton code must say in its description that the suite was run on a GPU.

## 2. No known large runtime or memory overhead

Principle: **1M cells in minutes**, on CPU as well as GPU, for loading, export and everything in `attar.eval`.

The list below is a rule for `attar.eval` and the shared core (`Design`, netlist edits, `attar.io`). An engine in
`attar.algo` may be slower: it only has to say so. For a new engine, or a change that makes one slower, its docstring or
`docs/api.md` gives how its time grows with the design and a measured time on a named design. There, a missing statement
is a finding; a stated cost is not.

- Python loops over cells, pins, nets, rows or gcells in a path that scales with the design; per-element `.item()`,
  `.tolist()`, `.cpu()` or other host syncs inside loops.
- Quadratic work or allocations shaped (cells x rows), (nets x nets) and the like; GPU allocations with no bound on
  large designs (memory must stay within a 16 GB GPU on the largest zoo designs).
- Fixed iteration counts written for CUDA graphs that also run in full on the CPU (need an early exit there).
- Work recomputed on every call that the code could cache, or a full recompute where an incremental path exists.
- C++ helpers take the thread count from `torch.get_num_threads()`, never `os.cpu_count()`.
- A change to a hot path should state measured time before and after in the PR description.

## 3. Attar's design philosophy

- **Three parts.** A `Design` holds the state; `attar.eval` measures it (the `Evaluator` and the OpenSTA / OpenROAD
  ports); `attar.algo` holds the engines that change it. Research methods (surrogate or differentiable models, learned
  predictors, tuned heuristics) are welcome in `attar.algo`, never in `attar.eval`. Two things in `attar.eval` are fine: a
  metric's smooth form with its gradient (`wa_value_grad`), and the timer's side of design edits (`timing/sizing.py`,
  `timing/inplace.py`: `d.resize`, `d.edit()`).
- **Facts and capabilities.** An engine or metric declares the facts it needs (`attar/facts.py`) and raises
  `MissingFacts` without them. Missing facts are never filled in silently or with a guessed default; a fact an engine
  adds carries that engine's provenance.
- **Exact, not fitted (`attar.eval`).** Evaluators (timing, DRV, power, routing parasitics, legality, HPWL) port the
  algorithms of OpenSTA / OpenROAD from their source. Constants fitted to the validation designs, or hand-tuned caps and fudge
  factors that hide a failure instead of fixing its cause, are not accepted. A changed claim of agreement needs its
  validation page updated.
- **Tuned defaults (`attar.algo`).** An engine's defaults may be tuned; for a new or changed one, the docstring or `docs/api.md` says how they were
  chosen (on which designs, for what). Parameters are function arguments with those defaults: no parameter files,
  presets or per-design tables to load. Do not ask for other values unless one is shown to be wrong.
- **Determinism.** Legalization, STA, Evaluator metrics, RUDY, routing capacity, global routing and export are bitwise
  reproducible for the same input. A change that makes them depend on run order, float atomics or thread timing, or
  that changes their results without saying so in the PR, is a problem.
- **Self-contained designs.** A design folder works on any machine: manifests name sources by sha256, never by path;
  Attar reads no environment variables; no network access except `attar.fetch` from the Hub.
- **Users get a DEF.** `d.export` is the hand-off to the user's own flow (OpenROAD, Innovus, ICC2). ORFS hand-off code
  is Attar's internal validation (`attar/_slow_loop.py`, `tools/`) and must not appear in the public API, `d.status()`,
  README, `docs/api.md`, `docs/concepts.md` or examples.
- **Legality is honest.** `legality()` reports rules it does not check as unknown (`legal` is `None`), never as legal.
- **Repository contents.** `zoo/`, `benchmarks/`, `orfs_runs/` and `tools/distill_*.py` are never committed. Nothing
  public names an industrial partner, a partner project or a private benchmark.
