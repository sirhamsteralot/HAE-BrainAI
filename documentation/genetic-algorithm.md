# Genetic algorithm (`GeneticTrainer`)

The pool's topology and weights are evolved with a generational GA. Fitness is always
**minimized** (control-task scores are negated to fit this).

## Fitness

- **Combinational / sequential**: squared error over all samples/cycles/outputs, plus
  a **−0.25 bonus per output within 0.5 of target**. The bonus gives gradient off the
  "constant 0.5" plateau that plain squared error gets stuck on (fitness can go
  negative). PASS requires every output within 0.5 of target; the solved-fitness
  threshold used for early stopping is `−0.25 · samples · outputs + 0.001`.
- **Control**: `fitness = −score`, where score is survival cycles in the simulator.

## Generational step (`Evolve`)

1. Sort the population by fitness ascending (fittest first).
2. **Elites**: top 20% (`maxPopulationSize / 5`, at least 1) are deep-copied unchanged
   into the next generation.
3. **Offspring**: the remaining slots are filled by tournament selection (k=3, drawn
   from the elite group) → `DeepCopyPool` → `MutateConnections`.
4. Return the generation's best fitness.

Evaluation and offspring generation are parallelized with `Parallel.For` across the
population; each offspring gets its own deterministic RNG (`new Random(seed*31 + i)`)
because `Random` is not thread-safe.

## Mutation

`MutateConnections(rng, mutationsToMake, weightMutationMultiplier, deleteChance)`:
- `mutationsToMake` (base 100) random connection edits per offspring.
- Existing connection: weight += `±weightMutationMultiplier`, clamped to [-5, 5];
  then removed with probability `deleteChance` (base 0.5).
- Missing connection: added with probability `deleteChance`, weight in [-1, 1].

## Stagnation boost

Tracked in `UpdateStagnation`: improvement must be **>1%** (not any epsilon) to count.
After 25 epochs without a meaningful best-fitness improvement, mutation is
temporarily boosted (`mutationsToMake ×4`, `weightMutationMultiplier ×3`) and the
counter resets.

## Early stopping

All train loops (`TrainLoop`, `TrainSeqLoop`, `TrainControlLoop`) take an `isSolved`
callback and stop as soon as the task is solved (e.g. cart-pole prints
`SOLVED at epoch 1`). This saves most of the compute on easy tasks.

## Continual learning (curriculum mode)

`curriculum:t1,t2,...` trains seq tasks in order (explicit task switch). Two
mechanisms protect mastered tasks while later ones train (options A+D from
[continual-learning-options.md](continual-learning-options.md)):

- **A — importance-locked mutation**: after a task PASSes (all cycles within 0.5),
  `MeasureConnectionImportance` zeroes each connection in turn and records the
  fitness increase on that task (ablation importance, keyed by neuron indices which
  are stable across `DeepCopyPool`). `ApplyImportanceMap` stamps the map onto the
  whole population; `MutateConnections` then gates those connections by
  `1/(1 + importanceLockLambda·Importance)` (lambda = 4). Only solved tasks get locked.
- **D — replay penalty**: `TrainSeq`/`TrainSeqLoop` accept `replayTasks` +
  `replayWeight` (1.0); mastered tasks are re-scored every generation via
  `SeqFitnessOf` and added to the fitness. With `replaySampleFraction < 1.0`
  (10th CLI arg) this becomes **stochastic replay**: each generation samples a random
  subset of mastered tasks (deterministic per seed+generation; most recent always
  included) — cheaper on later tasks, but weakens the indirect-interference
  protection (measured: at 0.3 a locked task decayed to 6/12).

Curriculum training per task is two-phase: a **learn phase** (first 60% of epochs,
replayWeight = `learnReplayWeight`) then a **consolidate phase** (full replay weight).
Replay contribution is the **mean** over (sampled) mastered tasks, so adding tasks does
not rescale the fitness. After the last task, a **joint polish** (`TrainJointLoop`,
`polishEpochFraction`·epochs) trains on the mean fitness of all tasks together.
Measured: low learn-phase replay hurts retention (default 1.0); polish is neutral-to-
helpful; patterngen-first ordering is bad — keep input-driven tasks early.

After the last task, every task is re-evaluated on the final network — the forgetting
metric. Full PASS saves `best_curriculum_..._seed<N>.net` (Save format carries the
importance field).

## Reproducibility

- `Program.cs` defaults to seed `12311273`; the trainer is seeded
  (`new Random(seed)`), so runs are reproducible per seed.
- The optional 8th CLI arg `seedCount` runs `seed, seed+1, ..., seed+seedCount−1`
  in-process and prints `SWEEP RESULT: x/y PASS`.
