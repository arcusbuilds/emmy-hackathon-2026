# Four-minute compiler walkthrough

Use this as a rehearsal outline in your own words. The contest asks for a
3–5 minute video in your own voice that demonstrates your understanding.
No recording has been made. Publication and submission are explicitly prohibited
by the user's current instruction; this is a local explanation outline only.

## 0:00–0:30 — What goes in and what comes out

Show the command below, then open the input's `meta.json` beside `compile_file`.

```powershell
.venv/Scripts/python compile.py problems/r01_array_sum/k_sum_1_reduce.ir.json
```

Explain that Emmy deserializes the graph into typed statements, and this compiler
walks those statements to emit PTX directly. The kernel name comes from the IR;
the parameter order comes from metadata. Swapping two pointer parameters can
produce valid PTX that computes the wrong answer. No existing CUDA renderer or
`nvcc` performs this translation.

## 0:30–1:20 — Coordinates and registers

Show `Compiler.statement`'s `Tile` case and `Compiler.expr`.
One linear thread ID is decoded into axis coordinates using the axis extents.
An explicit bounds guard keeps excess launch threads out of the body. Index
expressions are evaluated recursively, flattened against the buffer's shape,
and converted from element offsets to byte addresses.

`reg` supplies virtual register names; ptxas later allocates physical registers.
Local definitions get fresh registers. Explain the regression where a nested
`Let("value", 99)` must not overwrite the outer `value = 3`.

## 1:20–2:15 — Reductions and softmax

Show `Compiler.loop`, `shuffle`, and `tree`, using `r01_array_sum`'s readable IR.
Each thread sums its strided portion. XOR shuffles combine lane results; a shared
tree combines warp results and broadcasts the answer.

The loop seeds its immediate accumulators with their operation's identity.
`seed=False` keeps a running accumulator across nested chunk loops instead of
resetting it on every chunk. The maximum identity comes from the IR operation
metadata, not a hardcoded choice in the lowering.

For online softmax, the state contains both a running maximum and a scaled sum.
When the maximum changes, the previous sum must be rescaled. Every component
is shuffled before executing the IR's ordered combine statements; independently
adding the sums would produce the wrong result.

## 2:15–3:00 — Matmul and memory ordering

Show the `CpAsyncCopy`, `CpAsyncCommit`, `CpAsyncWait`, and `Sync` cases.
The compiler follows the scheduled copies and barriers already present in the
IR. Waiting for asynchronous copies and synchronizing the participating threads
are separate steps.

The large matmul needs 73,728 bytes of shared storage, so its buffers use the
dynamic allocation provided by metadata. Compilation rejects an insufficient
allocation. Split-K matmul uses atomic additions, and the runner must honor
`zero_outputs` before every launch, including timed repetitions.

Small marked leaf loops are unrolled with constant index arithmetic. The 512-square
matmul improved by about 1.5x in paired runner measurements; large nested attention
loops remain compact. Numerical results are checked independently of timings.

## 3:00–4:00 — Demonstration and limits

Run one quick GPU check live:

```powershell
.venv/Scripts/python submit.py r01_array_sum --compiler compile.py
```

Show [the validation report](VALIDATION.md), distinguishing the 15 public
problems from the additional regression cases. Explain one case you understand,
such as an eight-thread reduction with only one input element or repeated atomic
launches that would otherwise accumulate previous results.

End with the actual limits: the hidden set is unavailable, unsupported dtypes
and operations fail explicitly. Timing observations come from a shared GPU with
unlocked clocks; they cannot establish a contest ranking.

## Optional rehearsal checklist

- [ ] Explain parameter order, loop seeds, and coupled softmax state without reading the source comments aloud.
- [ ] Rehearse the live command; keep recorded validation evidence available if the shared runner is busy.
- [ ] Record 3–5 minutes in your own voice and check that code and terminal output are legible.
