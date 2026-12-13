# CLI and tasks

## Usage

```bash
dotnet build IAIBrainAI
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll <task> <poolSize> <epochs> [runs] [seed] [connections] [population] [seedCount]
# or: dotnet run --project IAIBrainAI -- <task> <poolSize> <epochs>
```

| Arg | Default | Meaning |
|---|---|---|
| `task` | `xor` | task name, optionally prefixed `seq:` (temporal) or `control:` (rollout) |
| `poolSize` | 10 | number of compute/memory neurons (pool also gets 1 bias + task probes) |
| `epochs` | 100 | GA generations |
| `runs` | 5 | push cycles per sample before reading outputs (`runsToProcess`; keep 10 for combinational tasks — more caused recurrent washout) |
| `seed` | 12311273 | RNG seed; reproducible per seed |
| `connections` | 25 | initial random connections |
| `population` | 250 | GA population size |
| `seedCount` | 1 | >1 runs that many consecutive seeds and prints `SWEEP RESULT: x/y PASS` |
| `addNeuronChance` | 0 | per-mutation probability of growing a new neuron (NEAT-style split); pool capped at 3× `poolSize` |
| `replaySampleFraction` | 1.0 | curriculum mode: per-generation probability of re-scoring each mastered task (stochastic replay); most recent task always included |
| `learnReplayWeight` | 1.0 | curriculum mode: replay weight during a task's learn phase (first 60% of its epochs); 1.0 = full replay throughout (measured safer than low values) |
| `polishEpochFraction` | 0.25 | curriculum mode: after the last task, fraction of `epochs` spent in joint polish over ALL tasks (mean fitness) |
| `useGpu` | 0 | 1 = evaluate the population on the GPU (GpuEval, ComputeSharp); bit-parity with CPU verified (`gpu-parity` mode); only pays off for large pools — default CPU |

Each epoch prints `best` and `avg` fitness (lower = better), then per-sample outputs
with `OK`/`MISS` against expected, then `RESULT: PASS/FAIL`. On PASS the winning
network is saved to `best_<task>_seed<N>.net` (text format: `neuron <i> <type>` /
`conn <from> <to> <weight>`).

## Task modes

| Prefix | Example | Harness | Fitness |
|---|---|---|---|
| (none) | `xor` | `Tasks.Get` — combinational samples via `RunSample` | squared error − 0.25/output bonus |
| `seq:` | `seq:delay2` | `Tasks.GetSeq` — 12-cycle input streams via `RunSequence` | same, per cycle |
| `control:` | `control:cartpole` | `ControlTasks` simulators, rollout via score function | negated survival time |
| `curriculum:` | `curriculum:delay2,detect101` | trains seq tasks in order in ONE pool (explicit task switch); after each solved task its connections are importance-locked and the task is replayed while later tasks train; all tasks re-evaluated at the end (forgetting metric) | current task + Σ `replayWeight`·(mastered tasks) |
| `brain:` | `brain:delay2,detect101,patterngen,tflipflop` | multi-pool brain: one subpool per task, explicit task switch routes I/O to the active subpool, each subpool evolved solo (no interference by construction; mixed probe counts OK). Full PASS saves `best_brain_<task>_seed<N>.net` per subpool | per-subpool solo fitness |

## Available tasks (`Tasks.cs`, `ControlTasks.cs`)

- **Boolean (2→1)**: `xor`, `xnor`, `and`, `or`, `nand`; also `parity3`, `parity4`
- **Combinational**: `halfadder`, `fulladder`, `mul2bit`, `comparator`
- **Sequential (`seq:`)**: `delay2`, `detect101`, `patterngen`, `tflipflop`,
  `countmod4`, `updown`, `srlatch`, `copy` (NARX copy, 17 cycles); longer variants:
  `delay4` (24 cyc), `detect1010` (24 cyc), `countmod8` (1→3, 24 cyc), `copy12`
  (2→1, 25 cyc). Curriculum tasks must share input/output counts, e.g.
  `curriculum:delay2,detect101,patterngen` (1→1) or `curriculum:updown,srlatch` (2→2)
- **Control (`control:`)**: `cartpole` (4→1, max 500 cycles), `doublependulum`
  (4→1, max 1000 cycles; physics tuned to tau=0.02, torque=25 — the original
  tau=0.05/torque=10 capped survival at ~48)

Special mode: `gpu-parity` compares CPU vs GPU evaluation on the same pool (must be
within 1e-4). See `../FINDINGS.md` "GPU port" for benchmark numbers.

## Examples

```bash
# XOR, single seed
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll xor 5 800 10 12311273 25 500

# 4-seed sweep of XOR
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll xor 6 800 10 12311273 25 500 4

# Sequential memory task
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll seq:detect101 10 2000 10 1007 25 500

# Control task
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll control:cartpole 4 1000 10 12311273 25 500

# Continual curriculum: learn delay2, then detect101 without forgetting delay2 (one pool)
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll curriculum:delay2,detect101 10 6000 10 1007 25 500

# Multi-pool brain: one subpool per task — a single model holding all tasks
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll brain:delay2,detect101,patterngen,tflipflop 12 6000 10 1007 25 500
```

Curriculum tasks must share probe counts (inputs/outputs). On full PASS the winner is
saved to `best_curriculum_<t1+t2+...>_seed<N>.net`. See
[continual-learning-options.md](continual-learning-options.md) for the mechanism.

## Adding a task

- Combinational: add a `TaskDef` in `Tasks.cs` (`Inputs`/`Outputs` lists) and a case
  in `Tasks.Get`.
- Sequential: add a `SeqTaskDef` (`Stream` + `Expected` per cycle) and a case in
  `Tasks.GetSeq`; invoke with the `seq:` prefix.
- Control: add a simulator + score function in `ControlTasks.cs`, wire it into the
  `scoreFn` switch in `Program.cs`, invoke with the `control:` prefix.
