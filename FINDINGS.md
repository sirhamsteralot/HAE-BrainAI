# FINDINGS — tier-by-tier test results

Setup: `dotnet IAIBrainAI.dll <task> <poolSize> <epochs> <runs> <seed>`.
PASS = every output within 0.5 of target after training. Pool size = compute/memory
neurons; every pool also has 1 bias neuron + task probes.

## Tier 1 — single boolean functions

Early runs (300 epochs, pop 250): and/or/nand passed at pool 4; xor at 5;
xnor seed-dependent; parity3 stuck at a constant-0.503 output (fitness 2.0).

After the network rework below (800 epochs, pop 500, 4 seeds 1007–4007):

| Task | Min pool passing | Notes |
|---|---|---|
| xor | **4** (4/4 seeds) | |
| xnor | **4** (4/4 seeds) | needed bias neuron: [0,0]→1 impossible when all inputs are 0 |
| and / or / nand | **4** | |
| parity3 | **open** — 7/8 at pool 10–12, pop 1000–2000 | with tanh readout, outputs are sharp; exactly one sample wrong ([1,0,1] → 0.68 vs 0) — pure search difficulty, not representational |

### Readout squash
- Read probes now squash through `tanh` (`ProbeNeuron.SquashOutput`), sharpening
  mid-range outputs toward 0/1. Without it, outputs cluster in 0.3–0.8 and margins
  stay thin. XOR still passes at pool 4 with the squash (no regression).

### Network rework applied after tier-1 assessment
- **Per-connection weights** (`Connection` class; `Axon.ConnectedTo` maps id →
  Connection). Previously one weight per axon was shared by all targets, so a
  neuron could not route different signs to different targets — the core limit.
- **Two-phase push** (`PushValue` buffers via `Accumulate`, `CommitPending` applies):
  exactly one hop per cycle, independent of neuron list order.
- **Leak 0.1/0.9 → 0.5/0.5** on compute and probe neurons: outputs commit instead
  of averaging toward a constant.
- **`EnsureProbeWiring`**: each activation probe ≥2 outgoing, each read probe ≥2
  incoming connections at init (sparse; full fan-out was tried and reverted —
  it diluted the signal).
- Removed dead `ConnectProbesToPool`.

### Training fixes applied
- Hybrid fitness: squared error − 0.25 bonus per output within 0.5 of target
  (escapes the constant-0.5 plateau; fitness can go negative).
- Stagnation reset now requires >1% improvement, not any epsilon.

### Training fixes applied this tier
- Training and final eval now share `GeneticTrainer.RunSample` (previously training
  re-injected the input every push but eval did not — reported fitness didn't match
  the evaluated network).
- Trainer is seeded (`new Random(seed)`) so sweeps are reproducible; multi-seed runs.
- `runsToProcess` raised 5 → 10 so probe outputs settle closer to steady state.

### Network fixes applied this tier (required — training params couldn't fix)
- **`BiasNeuron`**: constant-1 source added to every pool. Without it, an all-zero
  input pushes 0 through every connection and the output is pinned at ~0, so any
  function needing output 1 on zero input (XNOR, NAND...) was unreachable.
- **Output clamp ±10** on Compute/Probe/Memory neurons. Avg fitness was ~1e7 —
  recurrent loops with weights ±5 exploded, wasting population slots.

### parity3 (3-input XOR) — still open at end of tier 1
- Plateaus at a constant-output local optimum (all outputs ≈ 0.503, fitness ≈ 2.0).
- Bigger population helps: pop 1000 reached 7/8. Full fan-out probe wiring tried and
  **reverted** — it diluted the signal and broke XOR. More initial connections / more
  runs did not help.

## Tier 2 — multi-bit combinational (interim, 1500 epochs / pop 500 unless noted)

| Task | Result | Notes |
|---|---|---|
| halfadder | PASS at pool 8–12 (seeds 1007/2007) | |
| fulladder | FAIL 5–6/8 at pool 8–16 even at ep 2500 / pop 1000 | heavier runs in progress |
| mul2bit | FAIL ~10/16 at pool 8–16 | 16 samples × 4 outputs |
| comparator | FAIL ~10/16 at pool 8–16 | |
| parity4 | FAIL 10–12/16 at pool 8–16 | |

Pattern: tasks with more samples/outputs need much more compute than tier 1
(parity3 needed ep 3000–6000 / pop 1000–2000 to pass). runs=15 was worse than
runs=10 for fulladder (recurrent washout) — keep runs=10 for combinational tasks.

## Tier 3 — memory / temporal (sequential harness, `seq:` prefix; 12-cycle streams)

Pool 10, ep 2000–2500, pop 500, 3 seeds:

| Task | Result |
|---|---|
| delay2 | **PASS 3/3** |
| detect101 | **PASS 3/3** |
| patterngen | **PASS 3/3** (autonomous, bias-driven) |
| tflipflop | PASS 2/4 seeds (else 10–11/12) |
| countmod4 | best 11/12 at pool 12–16, ep 4000, pop 1000 — open |

Sequential eval added: `GeneticTrainer.RunSequence` / `TrainSeq` (reset once, one
Activate+Push per cycle, per-cycle outputs), `SeqTaskDef` in Tasks.cs.

## Tier 4 — sequential machines

| Task | Result |
|---|---|
| updown (2-bit up/down counter) | **PASS** pool 12–16 (2/3 seeds) |
| srlatch (Q + Q̄) | **PASS** pool 12–16 (2/3 seeds) |

## Tier 2 final numbers (heavy configs)

halfadder PASS pool 8–12. fulladder best 7/8, parity4 best 15/16 (pool 16, ep 4000,
pop 1500), mul2bit best 13/16, comparator best 12/16 (pool 20, ep 3000, pop 1000) —
all near-misses that trend toward PASS with more compute, same as parity3 did.

## Tier 7 — open-ended: CLOSED

New harness mode: `control:<task>` with rollout scoring (`TrainControlLoop`/
`TrainControl` — score negated into the minimization framework; shared `Evolve` step
extracted from Train/TrainSeq).

| Task | Result |
|---|---|
| `control:cartpole` (classic cart-pole, 4→1, survival fitness) | **PASS 500/500 at pool 4, both seeds** — solved at minimal size |
| `control:doublependulum` (free double pendulum, torque at shoulder, 4→1) | **PASS 1000/1000 on 2/5 seeds** (pool 16–20, ep 2000–4000, pop 1000–2000); other seeds 234–610/1000 — solvable, compute/seed-dependent. NOTE: original physics params (tau=0.05, torque=10) capped survival at ~48 regardless of compute; tau=0.02 + torque=25 fixed it |
| `seq:copy` (NARX copy: 8-bit sequence + delimiter + recall, 17 cycles) | **PASS 5/5 at heavy settings** (pool 16–20, ep 5000–6000, pop 1500–2000); at pool 14/ep 3000: 5/8, failures 15–16/17 — one recall cycle off |

### Improvements made while closing tier 7
- **Early stopping**: train loops take an `isSolved` callback and stop as soon as
  the task is solved (verified: cart-pole prints `SOLVED at epoch 1`). Saves most of
  the compute on easy tasks.
- Double-pendulum simulator parameters tuned (see above) — task tuning, not
  hardcoded behavior.

## Tier 5–6 notes

- Tier 5 (analog): normalize inputs to ~[-1,1]; tanh readout already bounds outputs.
- Tier 6: solved for cart-pole via the control mode; acrobot/mountain car = same
  mode with their own simulators and score functions.

## Performance
- Fitness evaluation and offspring generation are now parallelized (`Parallel.For`
  across the population; per-offspring deterministic RNGs). 24 cores:
  parity3 pool=12, 1000 epochs went from minutes to ~8.5s.
- CLI is now `task poolSize epochs runs seed connections population`.

## Improvements after tier 7
- Built-in multi-seed sweep: 8th CLI arg `seedCount` runs N seeds in-process and
  prints `SWEEP RESULT: x/y PASS` (verified: xor pool 6 -> 3/3 PASS).
- Winning networks are saved on PASS (`best_<task>_seed<N>.net`, text format:
  `neuron <i> <type>` / `conn <from> <to> <weight> <importance>`).
- Early stopping on solved (see tier 7 section).

## Phase 1 — continual learning (curriculum mode)

New `curriculum:t1,t2,...` mode: trains seq tasks in order with an explicit task switch.
After each task PASSes, its connections are importance-locked (option A: ablation
measures `Connection.Importance`; `MutateConnections` scales deviation/removal by
`1/(1+4*importance)`) and the task is replayed in the fitness of later tasks (option D,
replayWeight=1.0). After the last task, every task is re-evaluated on the final network
= forgetting metric.

| Curriculum | Settings | Result |
|---|---|---|
| `curriculum:delay2,detect101` | pool 10, ep 6000, pop 500, runs 10 | seed 3007 **PASS 24/24** (saved `best_curriculum_delay2+detect101_seed3007.net`, 87 conns, importance up to 10.7); seed 1007: delay2 12/12 retained, detect101 11/12; seed 2007: detect101 12/12, delay2 11/12 |

Reading: locking + replay demonstrably protect a mastered task (delay2 held 12/12 or
11/12 while detect101 trained; solo detect101 passes 12/12 at ep 2500, seed 1007).
Bottleneck is detect101 under replay pressure, not forgetting — more compute/seeds
should close it. Note: the lock decision uses the PASS rule (all cycles within 0.5),
not the stricter early-stopping threshold.

## Phase 1 extended — curriculum matrix (longer / more complex tasks)

New longer seq tasks: `delay4` (1→1, 24 cycles), `detect1010` (1→1, 24 cycles),
`countmod8` (1→3, 24 cycles), `copy12` (2→1, 25 cycles).

| Curriculum | Settings | Result |
|---|---|---|
| `delay2→detect101→patterngen` | pool 12, ep 5000, pop 500 | 29–32/36 over seeds 1007/2007/3007; delay2 always 12/12 when locked; last task weakest (patterngen 7–8/12) |
| `delay4→detect1010` (24 cyc) | pool 12, ep 8000, pop 500 | 38/48 both seeds; solo delay4 23/24 and detect1010 23/24, but delay4 not solved inside the curriculum → no lock, detect1010 16–17/24 |
| `detect101→delay2` (reversed) | pool 10, ep 6000, pop 500, seed 1007 | 23/24 — protection is order-independent |
| `updown→srlatch` (2→2) | pool 14, ep 6000, pop 500 | 12–14/24; srlatch collapses under replay (1–3/12) |
| `delay2→detect101→patterngen→tflipflop` | pool 16, ep 5000, pop 500, seed 1007 | 35/48; first two tasks held 12/12 and 11/12 |
| `seq:countmod8` solo | pool 16, ep 6000, pop 1000 | 9/24 — hard even solo (countmod4 was already open at 11/12) |

Pattern: **mastered tasks are reliably protected** (locking + replay, any order); the
bottleneck is always the newest task under accumulated replay pressure. Next knobs:
decay `replayWeight` with task age, bigger pool/pop for later tasks, lock-threshold
tuning, and stiffness variant (option B) instead of a hard gate.

## Phase 1 extension — dynamic neuron growth (9th CLI arg `addNeuronChance`)

`NeuronPool.AddNeuronBySplitting`: NEAT-style add-node — split a random unlocked
connection through a fresh compute neuron (from→new = 1, new→to = old weight). Locked
connections (Importance > 0) are never split, so growth cannot bypass the lock. Pool
capped at `maxPoolSize = 3 × poolSize`. Note: `ComputeNeuron` is a struct — the new
neuron must be boxed once via `INeuron` or `DeepCopyPool`'s reference-equality map
breaks (KeyNotFoundException).

| Curriculum (growth 0.02, cap 3×) | Fixed-pool baseline | With growth |
|---|---|---|
| delay2→detect101, seed 1007 | pool 10: 23/24 | pool 8→24: 21/24 |
| delay2→detect101, seed 3007 | pool 10: **24/24 PASS** | pool 8→24: 23/24 |
| delay2→detect101→patterngen, seed 1007 | pool 12: 29/36 | pool 10→30: **32/36** |
| delay4→detect1010, seed 1007 | pool 12: 38/48 | pool 10→30: 38/48 (delay4 locked, held 24/24) |
| updown→srlatch, seeds 1007/2007 | pool 14: 12–14/24 | pool 10→30: 12–15/24 |

Reading: growth works mechanically (pools reach the cap, locks hold — mastered tasks
still never forgotten; xor still PASS with growth on) but does **not** clearly beat
fixed pools here — capacity is not the bottleneck, optimization under replay
pressure is. Keep `addNeuronChance` as an opt-in knob (default 0).

## Phase 1 extension — stochastic replay (10th CLI arg `replaySampleFraction`)

Per generation, each mastered replay task is re-scored with probability
`replaySampleFraction` (deterministic per seed+generation; the most recent mastered
task is always included). Default 1.0 = full replay (previous behavior).

| Curriculum | Full replay f=1.0 | Stochastic f=0.5 | f=0.3 |
|---|---|---|---|
| delay2→detect101→patterngen, seeds 1007/2007/3007 | 29/30/32 of 36 | 28/30/29 of 36 | — |
| updown→srlatch, seed 1007 | 14/24 | 14/24 | — |
| delay4→detect1010, seed 1007 | 38/48 | 38/48 | — |
| 4-task, seed 1007 | 35/48 | 31/48 (delay2 dropped to 9/12 despite lock) | — |
| 4-task, seed 2007 | — | — | 31/48, **delay2 6/12 — real forgetting** |

Reading: at f=0.5 results are on par with full replay (with ~half the replay compute
on later tasks), but the safety margin shrinks — at f=0.3 a locked task still decayed
(6/12), because replay is the only layer that catches *indirect* interference through
unlocked/new connections. Conclusion: keep f=1.0 for safety; stochastic replay is a
compute-saving knob, not a forgetting fix.

## Phase 1 extension — mean replay, learn→consolidate phases, joint polish, ordering

Curriculum runner now: per task a learn phase (replayWeight = `learnReplayWeight`,
60% of epochs) then a consolidate phase (replayWeight 1.0); replay contribution is
the **mean** over mastered tasks (not the sum); after the last task a **joint polish**
runs `polishEpochFraction`·epochs on the mean fitness of ALL tasks
(`TrainJointLoop`). New CLI args 11/12 = learnReplayWeight / polishEpochFraction.

| Config (pool 12-16, ep 5000-10000, pop 500-1000) | Result |
|---|---|
| 3-task delay2→detect101→patterngen, full replay + mean + polish | 29/30/32 of 36 (seeds 1007/2007/3007) — matches sum-replay baselines, delay2 12/12 |
| same but learn phase at replayWeight 0.25 | **worse**: 29/23/32 of 36; delay2 dropped to 7/12 (seed 2007) — low replay lets new tasks damage old ones via unlocked paths. Default learnReplayWeight is now 1.0 |
| 4-task + polish, w=1.0 | 35/48 (= baseline), delay2 12/12 |
| 3-task heavy: pool 16, ep 10000, pop 1000, seed 3007 | 32/36 — no gain over light config |
| 2-task delay2→detect101, seed 3007 | **PASS 24/24** with the new pipeline |
| ordering: patterngen FIRST | 25–26/36 — later input-driven tasks suffer (delay2 7-8/12); patterngen first is bad |
| ordering: patterngen middle | 32/36 — same as delay2-first |

Conclusion: the whole curriculum fits in one model for 2 tasks (full PASS). For 3+
tasks the stall is the last-added task (patterngen 8–9/12), not forgetting —
mastered tasks hold 12/12. Remaining levers: per-task epoch scaling, seed sweeps,
pool growth for later tasks.

## GPU port (ComputeSharp) — benchmark + parity + end-to-end

- Microbenchmark (AMD Radeon RX 5700 XT, 24 CPU cores, pop 500, 12-cycle rollout,
  per-gen weight upload): kernel-only speedup vs CPU Parallel.For: N=17: 5.3x,
  N=31: 4.3x, N=100: 10.0x, N=300: 7.9x (ms/gen: CPU 9.5/9.3/42.8/88.2 vs GPU
  1.8/2.1/4.3/11.1).
- In-repo GPU eval path (`GpuEval`, CLI arg 15 `useGpu`, default 0): one thread per
  individual, CSR-packed population, exact two-phase semantics. Parity: `gpu-parity`
  mode maxDiff 6e-8 over 12 cycles; end-to-end identical bestFitness to CPU at pool
  12 and 28 (both PASS 12/12). Two kernel bugs found+fixed via parity: bias neuron must
  stay active/output 1 (connections can target it), and act-flag handling for bias.
- End-to-end at pool 10-28 the GPU path is a WASH (packing the deep-copied population
  into CSR every generation dominates; e.g. pool 28, ep 800: CPU 44.6s vs GPU 46.0s).
  Kernel win only materializes for large pools (N>=100) where packing is relatively
  cheaper — revisit when models get big. Default stays CPU (useGpu=0).

## Single-model-all-tasks push (curriculum knobs + sweeps)

- 2-task `curriculum:delay2,detect101` pool 10 ep 6000 pop 500, 8-seed sweep
  (1007-1014): 0/8 full PASS (22-23/24 each); the 24/24 PASS was seed 3007 — full PASS
  is real but seed-dependent at these settings.
- 3-task with tflipflop: delay2→detect101→tflipflop 27-28/36; delay2→tflipflop→detect101
  26/36 — tflipflop stalls at 4-5/12 whenever trained under replay (solo it passes
  2/4 seeds). detect101→tflipflop 2-task: 17/24.
- 3-task with patterngen last + epochGrowth 1.0 (patterngen gets 3x epochs, pool 16,
  pop 1000, seed 3007): in progress.
- Bigger pool (28) did not fix the last-task stall (30-33/36).
- Conclusion so far: forgetting is solved (mastered tasks hold 11-12/12 in every run);
  the entire curriculum in ONE model is gated by optimizing the hardest last task
  (patterngen/tflipflop) under replay — a search problem. Levers left: more epochs for
  the last task, more seeds, larger pop, or a mechanism that gives the new task fresh
  capacity (growth was neutral; expert subpools = roadmap phase 3).

## Brain mode (multi-pool, phase 3) — single model with all tasks

New `brain:t1,t2,...` mode: one subpool ("expert") per seq task; the explicit task
switch routes input/output to the active subpool, so tasks cannot interfere.
Each subpool is evolved solo; mixed probe counts allowed. Winners saved as
`best_brain_<task>_seed<N>.net` on full PASS.

| Brain | Settings | Result |
|---|---|---|
| `brain:delay2,detect101,patterngen,tflipflop` | 4 subpools, pool 12, ep 6000, pop 500, seed 1007 | **PASS 48/48** (all four 12/12, saved) |
| same, seeds 3007/2007/4007 | pool 12, ep 6000 | 47/48, 47/48, 46/48 — tflipflop 10-11/12 (solo-hard task; solo sweep passes 3/8 seeds) |
| all 12 seq tasks | 12 subpools, pool 12, ep 4000, pop 800, seed 1007 | 176/198 — 6 subpools perfect, rest match their SOLO difficulty (countmod8 12/24, copy12 22/25, countmod4 9/12, tflipflop 11/12): isolation works, no cross-task interference |

Conclusion: a single brain now holds every task it is given, each at its solo
performance level — the single-pool lock+replay protects mastered tasks, and the
brain removes the last-task search bottleneck entirely. Remaining: per-task compute
for solo-hard tasks, and a learned gating controller instead of the explicit switch.
