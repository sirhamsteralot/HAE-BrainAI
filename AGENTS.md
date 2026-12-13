# AGENTS.md — HAE-BrainAI

## What this project is

An experimental neuroevolution AI in C# (.NET): a custom recurrent "brain" of analog
neurons (`NeuronPool`) trained by a genetic algorithm (`GeneticTrainer`) instead of
backpropagation. The current benchmark task is XOR (2 inputs → 1 output).

**Current design goal: do as much as possible with as few neurons as possible.**
When changing anything, prefer solutions that keep small pools trainable (measured:
XOR is solved with a 5-neuron pool + 3 probes; 4 neurons cannot represent it).
**Ultimate goal** (self-evolving brain, continual learning without forgetting,
controller subpool): see `documentation/vision.md`; phased plan in
`documentation/roadmap.md`.

## Layout

```
├── documentation/        docs: README (index), vision (ultimate goal), roadmap, continual-learning-options, architecture, genetic-algorithm, cli-and-tasks, benchmarks
├── FINDINGS.md           full tier-by-tier benchmark log
├── TASKS.md              benchmark ladder definition (tiers 1-7)
└── IAIBrainAI/
    ├── Program.cs        entry point; CLI args: <task> <poolSize> <epochs> <runs> <seed> <connections> <population> [seedCount] [addNeuronChance] [replaySampleFraction] [learnReplayWeight] [polishEpochFraction]
    │                     task = name, seq:name (temporal), control:name (cartpole, doublependulum), curriculum:t1,t2,... (continual, one pool), brain:t1,t2,... (multi-pool experts)
    │                     addNeuronChance = per-mutation chance to grow a neuron (NEAT-style split, cap 3x poolSize; 0 = off)
    │                     replaySampleFraction = curriculum: per-generation sample prob of each mastered replay task (1.0 = full replay)
    │                     learnReplayWeight = curriculum replay weight during a task's learn phase (1.0 = full; lower measured unsafe)
    │                     polishEpochFraction = curriculum: joint-polish epochs after the last task, as a fraction of epochs
    │                     useGpu = 1 runs population eval on GPU (GpuEval/ComputeSharp; parity-checked; default 0 = CPU)
    ├── GeneticTrainer.cs population GA: fitness, elites, tournament selection, mutation
    └── Network/
        ├── INeuron.cs        interface: Axon, ActivationFunction, PushValue, Reset
        ├── Axon.cs           weighted outgoing connections (per-connection weights)
        ├── Connection.cs     single weighted edge (target + own weight)
        ├── BiasNeuron.cs     constant-1 source (evolvable bias)
        ├── NeuronPool.cs     neuron container; Activate/PushNeurons/Reset/MutateConnections
        ├── ComputeNeuron.cs  processing unit (softplus negatives, linear positives)
        ├── MemoryNeuron.cs   state unit (stores last input)
        └── ProbeNeuron.cs    input (activation) / output (read) interface neurons
```

## Build & run

```bash
dotnet build IAIBrainAI
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll <task> <poolSize> <epochs> [runs] [seed] [connections] [population] [seedCount]
# or: dotnet run --project IAIBrainAI -- <task> <poolSize> <epochs>
# seedCount>1 runs that many seeds and prints "SWEEP RESULT: x/y PASS";
# winning networks are saved to best_<task>_seed<N>.net on PASS
```

Each epoch prints `best` and `avg` fitness (squared error, lower = better), then the
final per-sample outputs are printed after training.

## Conventions / invariants (don't break these)

- Signals propagate as `OutputValue * connection.Weight` — per-connection weights, always applied on push.
- Connection weights are clamped to [-5, 5] (`NeuronPool.MinWeight/MaxWeight`).
- `Reset()` must be called on a pool before each evaluation sample so state never leaks.
- `PushNeurons()` is two-phase: push (buffer) then commit — exactly one hop per cycle.
- No self-connections (from == to is skipped).
- `DeepCopyPool` uses a reference-equality map; never positional indexing.
- `Connection.Importance` is the continual-learning lock (ablation-measured on a
  mastered task); `MutateConnections` scales that connection's deviation/removal by
  `1/(1 + importanceLockLambda * Importance)` (lambda = 4). `DeepCopyPool` and `Save`
  carry it (`conn <from> <to> <weight> <importance>`).
- Dynamic growth (`AddNeuronBySplitting`) never splits a locked connection and never
  exceeds `maxPoolSize`. `ComputeNeuron` is a struct: box new neurons once via `INeuron`
  before adding to `NeuronSet`/connections (DeepCopyPool maps by reference).
- Elites = top 20% of a fitness-sorted generation; offspring via tournament selection (k=3).
- Stagnation: 25 epochs without best-fitness improvement → mutation rate temporarily boosted.
- Fixed seed (12311273) in Program.cs for reproducible runs.

## Testing

No test project. Verify by running XOR: a correct solution prints outputs rounding to
`0, 1, 1, 0` for inputs `[1,1] [1,0] [0,1] [0,0]`. Build must be warning-free.
