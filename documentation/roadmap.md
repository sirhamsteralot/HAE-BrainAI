# Roadmap

Long-term destination: [vision.md](vision.md) — a self-evolving brain that learns tasks
progressively and autonomously, without forgetting. Near-term: prove continual
learning in a single pool. Benchmark ladder: [`../TASKS.md`](../TASKS.md), results log:
[`../FINDINGS.md`](../FINDINGS.md). Forgetting-protection decision:
[continual-learning-options.md](continual-learning-options.md).

## Phase 0 — Benchmark ladder (done)

Tiers 1–7 exercised and measured (see `../FINDINGS.md`):

- Tier 1 boolean gates: xor/xnor/and/or/nand PASS at pool 4; parity3 open (7/8).
- Tiers 2–4 combinational/sequential: halfadder PASS pool 8–12; delay2, detect101,
  patterngen PASS 3/3 at pool 10; updown, srlatch PASS pool 12–16; fulladder/mul2bit/
  comparator/countmod4 near-misses, compute-bound.
- Tier 7 control/open: cartpole 500/500 at pool 4; doublependulum 1000/1000 on 2/5
  seeds; seq:copy (NARX) 5/5 at heavy settings.

## Phase 1 — Continual learning in a single pool (done — first proof)

Goal: train `seq:delay2` to PASS, switch (explicit task switch), train
`seq:detect101`, then re-evaluate delay2 — forgetting metric = delay2 cycles still
within 0.5 of expected. **Result: PASS** — `curriculum:delay2,detect101` at pool 10,
ep 6000, pop 500: seed 3007 full PASS 24/24; seeds 1007/2007 near-miss (one task 12/12,
other 11/12). Forgetting is rare (≤1 cycle) thanks to locking + replay. Extended matrix (3–4 task curricula,
24-cycle tasks, 2→2 machines, reversed order) in `../FINDINGS.md`: mastered tasks
are reliably protected in any order; the newest task under accumulated replay is the
bottleneck. Next knobs: replayWeight decay with task age, stiffness variant (B),
bigger pools for later tasks.

1. **Curriculum runner**: train task A → PASS, switch, train task B, re-eval both
   (new mode, e.g. `curriculum:delay2,detect101`).
2. **D baseline (replay)**: combined fitness `fitnessB + w·fitnessA` using buffered
   task-A samples — external buffer used for baseline and measurement only.
3. **A (locking)**: `Importance` field on `Connection`, measured by ablation on task A
   (perturb weight, re-evaluate A); `MutateConnections` skips/scales high-importance
   connections; `DeepCopyPool` and `Save` carry the field. Protection lives in the
   weights + memory neurons, per the decision.

**Success criteria**: delay2 and detect101 both PASS after sequential training at
pool ~10–12 (their known solo sizes), forgetting metric 12/12.

## Phase 2 — Consolidation variants and harder curricula

- Compare A vs B (per-connection stiffness) vs A+D on 3+ task curricula and mixed
  combinational/sequential orders; forgetting vs compute cost.
- Generalize the curriculum runner to N tasks: `curriculum:a,b,c,...` (works today).
- Replay tuning: stochastic replay (`replaySampleFraction`) tested — f=0.5 on par
  with full replay but thinner safety margin, f=0.3 shows real forgetting; keep 1.0.
  Mean-normalized replay + learn→consolidate phases + joint polish implemented; the
  low-replay learn phase measured **harmful** (default `learnReplayWeight` = 1.0).
  Whole curriculum in one model: 2 tasks full PASS (24/24); 3+ tasks stall on the
  last-added task, mastered tasks hold. Remaining: per-task epoch scaling, seed sweeps,
  adaptive replay weight (restore full weight when a mastered task degrades).

## Phase 3 — Multi-pool brain: experts + training center (brain mode done)

- `brain:t1,t2,...` implemented: one subpool per task, explicit task switch routes I/O,
  each subpool evolved solo. **PASS 48/48** on `brain:delay2,detect101,patterngen,tflipflop`
  (pool 12, ep 6000, seed 1007); all-12-task brain matches solo per-task difficulty.
- Remaining: learned gating controller (small pool deciding which subpool is active)
  instead of the explicit switch; per-task compute for solo-hard tasks.

## Phase 4 — Autonomy: self-generated stimuli, lifelong learning

- Brain generates its own input streams over its lifetime (bias-driven autonomous
  dynamics, patterngen-style) instead of an external task list.
- Persistent control environment (cartpole/doublependulum world keeps running);
  skills learned through trial and error, no per-task reset.

## Standing constraints

- Keep small pools trainable (current design goal, AGENTS.md); warning-free build;
  reproducible seeds; record every phase's measurements in `../FINDINGS.md` and update
  this roadmap's status.
