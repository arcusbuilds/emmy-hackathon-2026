# Emmy Hackathon Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build and verify a competitive compiler across all five categories, with broader correctness evidence, measured optimization, and a walkthrough outline. Keep all work local: the user explicitly prohibited submission.

**Architecture:** Keep the existing recursive typed IR-to-PTX compiler and reuse the organizer's runner client. Extend coverage and retain optimizations only after correctness and paired performance checks. No publication, push, PR, public comment, or contest submission is authorized.

**Tech Stack:** Python 3.12+, emmy-ml==0.3.11, NumPy, requests, unittest, PTX 8.0 targeting sm_89, hosted RTX 5090 runner.

**Spec:** Repository `TASK.md`, `MVP.md`, `README.md` (original challenge and submission sections), and `docs/API.md`; user selected all five categories. This is a continuation plan, not a proposal to rebuild the compiler.

## Global Constraints

- Submission command: `python compile.py path/to/kernel.ir.json > out.ptx`.
- Use `Graph.from_dict` to load typed IR. Do not use Emmy's renderer, `emmy compile`, `nvcc`, or another compiler to perform the lowering.
- Entry name comes from KernelOp; argument order and launch geometry come from matching `meta.json`.
- Retain per-problem tolerances and `zero_outputs`; do not loosen tolerances to pass tests.
- Stay in `C:\Users\Srijan.Keshri\dev\contri\emmy-hackathon-2026` on the existing task branch `feat/kernel-ir-ptx-compiler`. No worktree or duplicate clone. Preserve `hand/p00.ptx`.
- Use `212402043+arcusbuilds@users.noreply.github.com` for all commit author/committer metadata.
- No push, remote file write, or PR update before the user sees exact changes and verification, gives feedback, and explicitly approves that version. Later changes invalidate that approval.
- No upstream PR is needed for this contest. Any PR requires separate approval; any public comment requires a specific draft and the user's explicit “post”.
- The submission needs a public source repository and a 3–5 minute video in the user's own voice demonstrating understanding. The checked-in README lists October 27, 23:59 AoE as the deadline; verify live requirements before submission.
- Do not add dependencies, a replacement runner, optimization passes, or unsupported hardware features merely to increase scope. Hidden-set success cannot be claimed from public results.

## Existing Baseline

Commit `b1550a0` contains `compile.py`, `test_compile.py`, `requirements.txt`, and the compiler README section. Previous execution verified 15/15 public problems and nine test methods, including eight synthetic GPU cases. These are historical results, not new runs performed while writing this plan.

Existing coverage includes changed shapes and entry names, subtraction with reordered arguments, partial-warp sum/min/max, nested loop seeding, lexical shadowing, predicate expressions, and segmented shared reductions. Reuse it. Documented limitations include supported f32/i32 arithmetic only, explicit operation coverage, and no swizzled copies, auxiliary producer threads, or tensor-core lowering.

## File Structure

| File | Responsibility and intended change |
| --- | --- |
| `test_compile.py` | Extend CLI rejection tests and GPU numerical/boundary tests; reuse existing classes and fixtures. |
| `compile.py` | Change only the existing lowering or validation method implicated by a reproduced failure. |
| `README.md` | Keep supported scope, setup, and verification commands accurate. |
| `docs/VALIDATION.md` | Record the tested compiler commit, exact commands, results, environment and limitations. |
| `docs/WALKTHROUGH.md` | Short demonstration outline and user recording checklist. |
| `submit.py`, `problems/`, `hand/` | Reference inputs and existing tooling; no planned edits. |

## Review Focus

Five gaps beyond the existing tests, each assigned below:

1. Ambiguous or inconsistent metadata: fail clearly with nonzero status and no PTX on stdout (Task 1).
2. Irregular reduction extents around subgroup boundaries: cover every valid element once, including threads with no element (Task 2).
3. Large finite softmax inputs and equal maxima: return finite, normalized results within the existing tolerance (Task 2).
4. Insufficient dynamic shared-memory launch allocation: reject compilation instead of emitting an unsafe kernel (Task 1).
5. Repeated atomic matmul launches: each launch starts with zeroed outputs; warmup and timed iterations must not accumulate previous results (Task 2).

---

### Task 1: Pin compiler rejection behavior

**Files:** Modify/test `test_compile.py`; conditionally modify `compile.py` (`compile_file`, `Compiler.compile`, `main`).

**Interfaces:** Consume `CompilerTests.compile(path) -> subprocess.CompletedProcess[str]` and existing temporary fixture pattern. Preserve `compile_file(path) -> str` and the public CLI contract. Produce tests for metadata and resource validation, without changing valid-input behavior.

- [x] **Step 1: Add `CompilerTests.test_invalid_metadata_has_no_ptx`.** Copy p00 IR and metadata into a temporary directory, then independently test duplicate `arg_order` entries, a missing argument, no matching entry, and two matching entries. Keep the original fixtures intact. For every variant assert:

  ```python
  self.assertNotEqual(result.returncode, 0)
  self.assertEqual(result.stdout, "")
  self.assertTrue(result.stderr.startswith("compile.py:"))
  ```

- [x] **Step 2: Add `CompilerTests.test_insufficient_dynamic_shared_memory_has_no_ptx`.** Copy m01's IR and metadata, set its launch `smem_bytes` from 73728 to 73727, compile the copy, and assert nonzero exit, empty stdout, and `"Shared storage requires 73728 bytes"` in stderr.
- [x] **Step 3: Run the two named tests** with `.venv/Scripts/python test_compile.py CompilerTests.test_invalid_metadata_has_no_ptx CompilerTests.test_insufficient_dynamic_shared_memory_has_no_ptx -v`. Existing guards should pass; do not introduce artificial failures or change production code when they do.
- [x] **Step 4: If a guard fails, preserve its failing test and fix the responsible existing method.** Run `.venv/Scripts/python test_compile.py -v`; all local tests must pass and GPU tests should be reported skipped.
- [x] **Step 5: Review and commit only this task's changed files** using the required noreply identity. No push.

### Task 2: Exercise numerical and launch variations

**Files:** Modify/test `test_compile.py`; conditionally modify the failing lowering method in `compile.py`.

**Interfaces:** Reuse `GPUVariants.check_kernel(body, shape, expected, block=64, grid=1, reverse=False)`. Add `GPUVariants.check_problem_inputs(self, problem: str, inputs: dict[str, np.ndarray], expected: dict[str, np.ndarray], *, warmup: int = 0, iters: int = 1) -> dict[str, np.ndarray]`. It consumes an existing single-kernel fixture and uses `compile_file`, `submit.post`, and `submit.RUNNER`; it returns checked output arrays keyed by buffer name and creates no new compiler interface.

- [x] **Step 1: Extend the partial-warp reduction test** to pairs `(extent, block) = (1, 8), (7, 8), (31, 32), (33, 32), (129, 32)`. Derive loop bound, stride, Tile extent and shuffle length from the pair. Use seed 0 f32 inputs and NumPy sum/min/max references, retaining `check_kernel`'s `rtol=1e-5, atol=1e-5`. This tests idle lanes and multiple strided iterations without inventing a new launch schedule for organizer fixtures.
- [x] **Step 2: Add `GPUVariants.test_softmax_large_finite_inputs` and `test_atomic_matmul_repeated_launches`** using the new helper. Until the helper exists these fail with an absent-method error; run the named tests to confirm the missing test support.

  Softmax cases use `f02_row_softmax`, shape `(64, 256)`: all entries 80; then alternating columns -80 and 80. Compute a float64 stable reference with `exp(x - max(x)) / sum(exp(x - max(x)))`, cast to f32. Assert finite results, shape equality, and:

  ```python
  np.testing.assert_allclose(got, expected, rtol=0.001, atol=1e-5)
  np.testing.assert_allclose(got.sum(axis=1), 1.0, rtol=0, atol=1e-5)
  ```

  Atomic matmul uses `m02_matmul_rect`: `x0 = ones((128, 256), float32)`, `x1 = ones((256, 64), float32)`, expected `full((128, 64), 256, float32)`. Request `warmup=2, iters=3`, retain `zero_outputs`, and compare with `rtol=0.001, atol=0.001`.

- [x] **Step 3: Implement `check_problem_inputs` in the existing test class.** Read fixture metadata and compile its IR; build `/run` arguments in `arg_order`, replacing each supplied input's `seed` with its flattened `data` list. Preserve entry, grid, block, shared bytes, output flags, and `zero_outputs`. Set `max_return` to at least the total expected output element count, and use `/compile` then `/run` via `submit.post`. Assert both responses are successful, outputs are untruncated, and each reshaped result matches the fixture tolerance. Return the checked arrays; the softmax test reads `results["softmax"]` for its finiteness and row-sum assertions.
- [x] **Step 4: Run `.venv/Scripts/python test_compile.py --gpu GPUVariants -v`.** If a numerical case fails, retain the reproduction and fix only the root lowering cause; otherwise retain compiler code unchanged. Do not hide runner connection failures as passes.
- [x] **Step 5: Review the numerical assertions and any production diff, then commit this task locally.** Expected result is every synthetic GPU case passing without tolerance changes.

### Task 3: Record reproducible verification of the candidate

**Files:** Create `docs/VALIDATION.md`; modify `README.md` only to link the evidence and correct any changed scope.

**Interfaces:** Consume the final compiler/test commit from Tasks 1–2. Produce a report keyed to that exact commit, with commands a reviewer can rerun. Use existing tools and a one-off shell loop rather than adding a test orchestration application.

- [x] **Step 1: Run `.venv/Scripts/python test_compile.py --gpu -v`.** Record test method count, synthetic case count, and exit status separately; they are not the same measure.
- [x] **Step 2: Execute all public problems serially**, retaining each output and failing the overall command if any problem fails:

  ```powershell
  $failedProblems = @()
  Get-ChildItem -LiteralPath problems -Directory | ForEach-Object {
      if (Test-Path -LiteralPath (Join-Path $_.FullName 'meta.json')) {
          & .venv/Scripts/python submit.py $_.FullName --compiler compile.py
          if ($LASTEXITCODE -ne 0) { $failedProblems += $_.Name }
      }
  }
  if ($failedProblems.Count) { throw ($failedProblems -join ', ') }
  ```

  Expected: 15 public problems pass, with each entry accepted by ptxas and compared under its original tolerance.

- [x] **Step 3: Verify packaging and hygiene.** Run `uv pip check --python .venv/Scripts/python.exe`, `.venv/Scripts/python -m py_compile compile.py test_compile.py`, and `git diff --check`. Inspect the commit author/committer identities and ensure `hand/` remains outside the staged files. Record a fresh-process compile duration for each public IR using `time.perf_counter()` around the existing compiler subprocess; report observations without inventing a contest time limit.
- [x] **Step 4: Write `docs/VALIDATION.md`.** Include tested commit SHA, Python/package versions, runner `/health` response fields, commands, pass counts, maximum absolute errors, and compile durations. State that GPU timings are indicative and hidden tests are unavailable. Keep the report as verification evidence; the workbook remains the sole in-flight task tracker.
- [x] **Step 5: Review the final code delta, commit documentation, and update the existing tracker row.** Note that a documentation-only commit follows the tested code SHA. A later code/test change requires fresh relevant verification before publication approval.

### Task 4: Prepare the walkthrough (publication cancelled by user)

**Files:** Create `docs/WALKTHROUGH.md`; no compiler changes planned.

**Interfaces:** Consume the verified commit and validation report; produce only a local explanation outline.

- [x] Draft the four-minute walkthrough using actual compiler functions and regression cases.
- Publication, pushes, PRs, public comments, contest form work, and recording/upload work are cancelled by the user's instruction. No approval request is pending.

## Plan Self-Review

- Core five-category implementation is already present; this plan adds evidence rather than replacing it.
- Each of the five review gaps maps to a named regression in Task 1 or 2.
- All paths and baseline interfaces were checked against `b1550a0`; GPU helpers reuse the existing runner protocol.
- Tasks 1–3 can proceed locally after plan review; Task 4 depends on a real user recording and explicit version-specific publication/submission approval.
- Native execution is recommended: the tasks share one small compiler and one test module, so independent implementation streams would add coordination without useful isolation.


## Competitive quality extension requested by the user

The user requested a first-place-quality solution and then explicitly prohibited
submission. All publication, push, PR, and form-submission work is cancelled. Local implementation and hosted test-runner verification remain allowed.
A win cannot be guaranteed. Prioritize correctness and readable code over speed.

### Task 5: Broaden meaningful scalar operation coverage

- [x] Add GPU references for exp_fast, exp2, log/log2/log10, rsqrt, tanh, sigmoid,
  and silu, including small magnitudes and saturation. Reuse typed synthetic IR,
  allow explicit inputs in the existing check_kernel helper, and use NumPy references.
- [x] Observe unsupported-operation failures, then extend Compiler.compute with
  direct PTX and stable arithmetic compositions; use no renderer or library compiler.
- [x] Retain accurate division/square root and explicit failure for unsupported types.
  Run new numerical tests and commit only after they pass.

### Task 6: Measure a bounded loop optimization

- [x] Preserve baseline PTX. Measure the same fixed input and launch geometry with
  warmups and repeated runs; validate numerical outputs for both variants.
- [x] Add a numerical test for an explicitly unrolled loop with carried state, plus
  a code-size check that prevents expanding outer attention loops exponentially.
- [x] Unroll only statically bounded, small, leaf loops marked unroll in the IR;
  keep runtime loops otherwise. Propagate constant loop coordinates through index
  arithmetic, preserving signed 32-bit semantics and scoped accumulators.
- [x] Compare paired baseline/candidate runs for matmul and attention. Keep only
  changes with a measured benefit and bounded compile time and output size.
- [x] Rerun all public cases and the complete regression suite after production
  changes; refresh validation, obtain one final whole-branch review, commit locally.

The validation report records tested revisions; baseline timings are explicitly separated from candidate results.

## Final verification and review

Code/tests: `12f65ef5ce18b13ffb248d790bc59eea3462b0fa`. All 15 public problems and 17 test methods / 36 GPU cases passed. One important review finding (inconsistent argument metadata) was reproduced, fixed, and verified; no deferred minor findings. Rank-zero IR outputs remain compatible with the fixture runner's one-element representation. Final evidence and decision boundaries are in `docs/VALIDATION.md`. All work remains local.
