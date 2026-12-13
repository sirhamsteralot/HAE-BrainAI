# HAE-BrainAI — Documentation

Experimental neuroevolution AI in C# (.NET 10): a custom recurrent "brain" of analog
neurons (`NeuronPool`) trained by a genetic algorithm (`GeneticTrainer`) instead of
backpropagation.

**Design goal: do as much as possible with as few neurons as possible.**
Measured: XOR is solved with a 4–5 neuron pool (+ bias + probes); the classic
cart-pole control task is solved at pool size 4.

## Contents

| Document | What it covers |
|---|---|
| [vision.md](vision.md) | Ultimate goal: self-evolving brain, continual learning without forgetting, controller subpool |
| [roadmap.md](roadmap.md) | Phases from benchmark ladder (done) to continual learning, expert pools, autonomy |
| [continual-learning-options.md](continual-learning-options.md) | Researched options for forgetting protection (locking/stiffness/gating/replay), mapped to the code |
| [architecture.md](architecture.md) | Neuron types, signal flow, connection model, invariants |
| [genetic-algorithm.md](genetic-algorithm.md) | Population GA: fitness, elites, tournament selection, mutation, stagnation, early stopping |
| [cli-and-tasks.md](cli-and-tasks.md) | Command line, task modes (`name`, `seq:name`, `control:name`), saved networks |
| [benchmarks.md](benchmarks.md) | Tier-by-tier benchmark results summary (full log: [`../FINDINGS.md`](../FINDINGS.md)) |

## Repository layout

```
HAE-BrainAI/
├── AGENTS.md               project instructions (conventions, invariants, build/run)
├── FINDINGS.md             full tier-by-tier benchmark log
├── TASKS.md                benchmark ladder definition (tiers 1–7)
├── documentation/          this folder
└── IAIBrainAI/
    ├── Program.cs          entry point + CLI parsing
    ├── GeneticTrainer.cs   population GA + evaluation loops
    ├── Tasks.cs            combinational + sequential task definitions
    ├── ControlTasks.cs     cart-pole / double-pendulum simulators + scoring
    └── Network/            neuron implementations (see architecture.md)
```

## Quick start

```bash
dotnet build IAIBrainAI
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll xor 5 800 10 12311273 25 500
# multi-seed sweep (8th arg): prints "SWEEP RESULT: x/y PASS"
dotnet IAIBrainAI/bin/Debug/net10.0/IAIBrainAI.dll xor 6 800 10 12311273 25 500 4
```

A correct XOR run prints outputs rounding to `0, 1, 1, 0` for inputs
`[1,1] [1,0] [0,1] [0,0]` and saves the winner to `best_xor_seed<seed>.net`.
See [cli-and-tasks.md](cli-and-tasks.md) for all arguments and tasks.
