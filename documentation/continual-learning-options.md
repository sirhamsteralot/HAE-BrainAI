# Forgetting protection — options for HAE-BrainAI

Answers open question #1 in [vision.md](vision.md): *which mechanism locks in / slows
down the connections that implement an old task when a new task is trained?*

## Decision (picked by owner)

- **Mechanism: A+D combo** — replay harness first (continual loop + forgetting
  metric), then importance-locked mutation as the actual locking.
- **Storage: inside the brain, not an external buffer.** The pool's `MemoryNeuron`s
  (identity activation, store last input) are the in-brain memory; old-task knowledge
  should be retained via locked connections into them and via the brain's own
  autonomous dynamics (self-generated replay — see vision.md #4). An external replay
  buffer is used **only as the measurement**: re-evaluate old tasks after each new one
  to compute the forgetting metric.
- **First curriculum: `seq:delay2` → `seq:detect101`** (both PASS 3/3 at pool 10).
- **Task signal: explicit task switch** (curriculum runner tells the brain which task
  is active); inferring the task from inputs alone is the long-term goal.

Key constraint of this project: **there is no backpropagation**. The GA is the only
update mechanism — mutation *is* the gradient. So gradient-based importance (EWC's
Fisher) has no direct equivalent; the natural substitutes are **perturbation /
ablation importance** (temporarily change a weight, measure the fitness drop on the
old task — exactly what the GA already does during mutation) and **structural
isolation**.

Research basis: EWC / Synaptic Intelligence / MAS (regularization, importance-weighted
slowdown), PackNet / Progressive Networks (parameter isolation), Benna–Fusi cascades
of plasticity (per-synapse fast/slow states, i.e. stiffness), Expert Gate / MoE
lifelong learning (gating), experience replay (rehearsal on buffered old-task data —
works fine in neuroevolution as a fitness penalty on old tasks).

## Options mapped to this codebase

| # | Option | Mechanism | Code hooks | Pros | Cons |
|---|---|---|---|---|---|
| A | **Importance-locked mutation** (EWC/SI-like, gradient-free) | After task A is solved, measure each connection's importance by perturbation: set weight to 0 (or ±δ), re-evaluate task A, importance = fitness increase. Store `Importance` on `Connection`; in `MutateConnections` skip or scale deviation by `1/(1+λ·importance)` | `Connection` + field; `DeepCopyPool`/`Save` must copy/serialize it; `MutateConnections` gating; importance helper in `GeneticTrainer` | Closest to the "lock in the connections that make task A work" vision; minimal structural change; importance measured with the existing eval | Needs a task-boundary signal; importance measured once per task (EWC) or continuously (SI, costlier); O(connections × samples) evals per task — fine at tiny pool sizes |
| B | **Per-connection stiffness** (consolidation cascade, Benna–Fusi-like) | Each connection also carries a plasticity/stiffness value that grows with importance or age; mutation amplitude scaled down by it. Can itself be evolvable | Same as A plus a rule for when stiffness grows | Online, biologically motivated, no hard task boundary needed; degrades gracefully | Two evolvable parameters per connection; needs a stiffness-update rule; slower to consolidate |
| C | **Expert subpools + gating** (Progressive nets / Expert Gate / MoE) | Brain = several `NeuronPool`s, one per task/cluster; a small controller pool routes inputs and gates which pool is active / gets mutated | New `Brain` container; controller = small pool or task-ID input; per-pool `MutateConnections` | Zero forgetting by isolation; matches the "experts + training center" vision; controller itself evolvable | Biggest architectural change; gate needs task identity or context; pools don't share features |
| D | **Replay buffer / forgetting penalty** | Keep old task samples (and/or saved winners) and include them in fitness while training the new task: `fitness = fitnessNew + w·fitnessOld` | Trivial: `Train`/`TrainSeq` already take input/output lists — concatenate; gives the forgetting metric for free (re-eval old tasks after each new one) | Cheapest to build; directly measurable; standard strong baseline; no new per-connection state | Doesn't "lock" anything — just keeps selection pressure; memory grows with task count |
| E | **Population-level experts** (speciation-like) | Seed each new task's population with frozen winners of old tasks; combined fitness selects individuals that do both | `population` init in `Program`/curriculum runner; freeze = no mutation for those slots | Zero forgetting candidates always present; NEAT-like (speciation protects innovations) | Population slots consumed by old experts; needs combined-fitness weighting |

## Recommendation

Prototype **D first, then A on top** (the classic replay + consolidation combo):

1. D gives the continual harness and the forgetting metric immediately: curriculum mode
   trains task A → PASS, then task B with `fitness = fitnessB + w·fitnessA` (A's samples
   buffered), then re-evaluates A.
2. A then adds the actual "locking": ablation-importance per connection after A, enforced
   as mutation gating in `MutateConnections`, so B's training physically cannot rewrite
   A's critical connections.

C/E are the structural endgame (multi-pool brain with a training center) once A+D
proves the continual loop works in a single pool.

## First-experiment sketch (single pool)

```
curriculum: [taskA, taskB]  (e.g. xor -> and, or seq:delay2 -> seq:detect101)
1. train taskA to PASS (existing TrainLoop) -> save winner + buffer its samples
2. measure per-connection importance on taskA by ablation (option A) or just buffer (D)
3. train taskB with gated mutation (A) / combined fitness (D)
4. re-eval taskA and taskB on the final pool -> forgetting metric = taskA samples still within 0.5
```
