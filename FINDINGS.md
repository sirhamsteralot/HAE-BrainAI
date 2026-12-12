# FINDINGS — tier-by-tier test results

Setup: `dotnet IAIBrainAI.dll <task> <poolSize> <epochs> <runs> <seed>`.
PASS = every output within 0.5 of target after training. Pool size = compute/memory
neurons; every pool also has 1 bias neuron + task probes.

## Tier 1 — single boolean functions (300 epochs, runs=10, seeds 1007/2007)

| Task | Min pool passing | Notes |
|---|---|---|
| and / or / nand | **4** (both seeds) | trivial gates solved at minimum size |
| xor | **5** (4 passes on 1/2 seeds) | reliable from 5 |
| xnor | 6–10, seed-dependent | needed bias neuron: [0,0]→1 is impossible when all inputs are 0 |
| parity3 | FAIL at ≤10 / 300 epochs | needs longer training; see below |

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
