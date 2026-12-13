# Architecture

The "brain" is a `NeuronPool`: a flat list of `INeuron` objects connected by weighted
edges. There is no layered structure — any neuron can connect to any other (except
itself), which makes the pool a recurrent network.

## Neuron types (`IAIBrainAI/Network/`)

| Type | File | Role | Activation |
|---|---|---|---|
| `BiasNeuron` | `BiasNeuron.cs` | Constant-1 source, always active, ignores input/`Reset` | output = 1 |
| `ComputeNeuron` | `ComputeNeuron.cs` | Processing unit | positive input: linear; negative: softplus `ε·(e^(x/ε) − 1)` with ε=0.1; blended 50/50 with previous output; clamped to ±10 |
| `MemoryNeuron` | `MemoryNeuron.cs` | State unit — stores last input verbatim | identity, clamped to ±10 |
| `ProbeNeuron` | `ProbeNeuron.cs` | Interface to the outside world. **Activation (write) probes** receive inputs; **read probes** produce outputs | 50/50 blend with previous output; read probes additionally squash through `tanh` (`SquashOutput = true`) to sharpen 0/1 margins |

Every pool starts with 1 `BiasNeuron` plus `poolSize` neurons split by
`computeToMemoryRatio = 5`: the first `poolSize/5` are `MemoryNeuron`s, the rest
`ComputeNeuron`s (`NeuronPool.InitializeTopology`). Task probes are added afterwards
with `AddProbes(readCount, writeCount)`.

The bias neuron is load-bearing: without it an all-zero input pushes 0 through every
connection and the output is pinned near 0, so any function needing output 1 on zero
input (XNOR, NAND, ...) is unreachable.

## Connections and signal flow

- `Axon.ConnectedTo` maps target-neuron index → `Connection { Target, Weight, Importance }`.
  **Each connection has its own weight** (not one weight per axon), so a neuron can
  route different signs/strengths to different targets.
- Signals propagate as `OutputValue * connection.Weight`, always applied on push.
- Weights are clamped to `[-5, 5]` (`NeuronPool.MinWeight/MaxWeight`).
- No self-connections (from == to is skipped at creation and mutation).
- `Connection.Importance` is the continual-learning lock: measured by ablation on a
  mastered task (`GeneticTrainer.MeasureConnectionImportance`), it scales mutation of
  that connection by `1/(1 + importanceLockLambda·Importance)` (lambda = 4) in
  `MutateConnections` — deviation and removal chance both shrink toward zero.

### Two-phase push — exactly one hop per cycle

`NeuronPool.PushNeurons()` runs two passes over all neurons:

1. **Push**: every activated neuron sends `OutputValue * weight` to its targets, which
   buffer it via `Accumulate` (into `pending`).
2. **Commit**: every neuron applies its buffered input via `CommitPending` →
   `ActivationFunction(pending)`.

Because the push reads only the *committed* value and writes only to the *pending*
buffer, one call = one hop, independent of neuron list order.

### Reset before every evaluation

`Reset()` zeroes output/activated/pending on all pool neurons (bias is unaffected).
It must be called before each evaluation sample so state never leaks between samples.
`GeneticTrainer.RunSample` and `RunSequence` both do this.

## Evaluation modes

| Mode | Entry point | Protocol |
|---|---|---|
| Combinational | `GeneticTrainer.RunSample(pool, inputs)` | `Reset()`, then `runsToProcess` cycles of `Activate(inputs)` + `PushNeurons()` (input held active), then `OutputSnapshot()` |
| Sequential (`seq:`) | `GeneticTrainer.RunSequence(pool, stream)` | `Reset()` once, then one `Activate` + `PushNeurons` per cycle, recording outputs every cycle |
| Control (`control:`) | score functions in `ControlTasks.cs` call `RunSample`-style stepping inside a physics rollout | score = survival time, negated into the minimization fitness |

Training and final evaluation share `RunSample`/`RunSequence`, so reported fitness
matches the evaluated network exactly.

## Topology initialization and mutation

- `RandomConnectionStep(random, n)` adds `n` random connections (random endpoints,
  weights in [-1, 1]), then `EnsureProbeWiring` guarantees every activation probe ≥2
  outgoing and every read probe ≥2 incoming connections to non-probe neurons
  (sparse on purpose — full fan-out diluted the signal and was reverted).
- `MutateConnections(random, count, deviationMultiplier, deleteChance, addNeuronChance)`
  per mutation: either perturb an existing weight by `±deviationMultiplier`
  (clamped), add/remove the connection with probability `deleteChance`, or — with
  probability `addNeuronChance` — grow a neuron via `AddNeuronBySplitting`.
- **Dynamic growth** (`AddNeuronBySplitting`, NEAT-style add-node): split a random
  *unlocked* connection through a fresh compute neuron (from→new weight 1,
  new→to keeps the old weight; direct connection removed). Locked connections
  (Importance > 0) are never split, so growth cannot bypass the importance lock.
  The pool is capped at `maxPoolSize` (3× `poolSize`). Gotcha: `ComputeNeuron` is a
  struct — box the new neuron exactly once via `INeuron`, or `DeepCopyPool`'s
  reference-equality map breaks.

## Copying and saving

- `GeneticTrainer.DeepCopyPool` uses a `ReferenceEqualityComparer` map
  (never positional indexing) to copy neurons and rewire connections.
- `NeuronPool.Save(path)` writes a text format: `neuron <i> <type>` lines
  (`bias|memory|compute|read|write`) then `conn <from> <to> <weight> <importance>`
  lines. Winners are saved as `best_<task>_seed<N>.net` on PASS (curriculum:
  `best_curriculum_<t1+t2+...>_seed<N>.net`).

## GPU evaluation (`GpuEval.cs`)

Optional batched GPU path (`useGpu=1`): the population is packed into CSR arrays
(per-neuron type, per-connection weight) and evaluated by one `SeqKernel` thread per
individual, reproducing the exact two-phase semantics (bias always active and output 1;
compute = softplus/linear + 0.5 blend + clamp; memory = identity; read probe = tanh).
Device buffers are reused across generations. Parity with CPU is verified by the
`gpu-parity` mode (maxDiff < 1e-4). End-to-end it only wins for large pools (kernel 5-10x
faster, but per-generation packing of the deep-copied population dominates at pool < ~50).

## Invariants (do not break)

1. Signal = `OutputValue * connection.Weight`, applied on push.
2. Weights clamped to [-5, 5].
3. `Reset()` before each evaluation sample.
4. `PushNeurons()` is two-phase: exactly one hop per cycle.
5. No self-connections.
6. `DeepCopyPool` via reference-equality map.
