using IAIBrainAI.Network;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace IAIBrainAI
{
    internal class GeneticTrainer
    {
        public List<NeuronPool> population;
        public int maxPopulationSize = 250;
        public int mutationsToMake = 100;
        public float deleteChance = 0.5f;
        public float weightMutationMultiplier = 1f;
        public int runsToProcess = 5;
        /// <summary>Per-mutation probability of growing a new neuron (NEAT-style
        /// split); 0 = fixed pool size.</summary>
        public float addNeuronChance = 0f;

        /// <summary>Stochastic replay: fraction of mastered replay tasks re-scored
        /// per generation (1.0 = all, the default). The most recent mastered task is
        /// always included.</summary>
        public float replaySampleFraction = 1.0f;
        private int replayGeneration = 0;

        /// <summary>When true and a GPU is available, population evaluation runs on
        /// the GPU (GpuEval) instead of CPU Parallel.For. Default false.</summary>
        public bool useGpu = false;

        public double LastAverageFitness { get; private set; }
        public double BestFitnessEver { get; private set; } = double.MaxValue;

        private const int baseMutationsToMake = 100;
        private const float baseWeightMutationMultiplier = 1f;
        private const int stagnationThreshold = 25;
        private int stagnationEpochs = 0;

        private readonly int seed;

        public GeneticTrainer(NeuronPool initialPool, int? seed = null) {
            this.seed = seed ?? Environment.TickCount;
            population = new List<NeuronPool>();
            population.Add(initialPool);
        }

        public void TrainLoop(List<List<float>> inputs, List<List<float>> outputs, int epochs, Func<double, bool>? isSolved = null)
        {

            if (inputs.Count != outputs.Count)
                throw new Exception("input count does not match output count for training!");

            for (int i = 0; i < epochs; i++)
            {
                double bestOfGeneration = Train(inputs, outputs);
                Console.WriteLine($"Epoch [{i}]: best {bestOfGeneration:F4} avg {LastAverageFitness:F4}");
                UpdateStagnation(bestOfGeneration);

                if (isSolved != null && isSolved(bestOfGeneration))
                {
                    Console.WriteLine($"SOLVED at epoch {i} (best {bestOfGeneration:F4})");
                    break;
                }
            }
        }

        // Shared by training and final evaluation so both measure identically:
        // reset state, hold the input active for every push cycle, then read outputs.
        public List<float> RunSample(NeuronPool pool, List<float> inputs)
        {
            pool.Reset();

            for (int i = 0; i < runsToProcess; i++)
            {
                pool.Activate(inputs);
                pool.PushNeurons();
            }

            return pool.OutputSnapshot();
        }

        // Sequential evaluation: reset once, then feed one input vector per cycle
        // (one Activate + one PushNeurons per cycle), recording outputs every cycle.
        public List<List<float>> RunSequence(NeuronPool pool, List<List<float>> stream)
        {
            pool.Reset();

            var trace = new List<List<float>>();

            foreach (var input in stream)
            {
                pool.Activate(input);
                pool.PushNeurons();
                trace.Add(pool.OutputSnapshot());
            }

            return trace;
        }

        public void TrainSeqLoop(List<List<float>> stream, List<List<float>> expected, int epochs, Func<double, bool>? isSolved = null,
            List<SeqTaskDef>? replayTasks = null, double replayWeight = 1.0)
        {
            if (stream.Count != expected.Count)
                throw new Exception("stream/expected cycle count mismatch!");

            for (int i = 0; i < epochs; i++)
            {
                double bestOfGeneration = TrainSeq(stream, expected, replayTasks, replayWeight);
                Console.WriteLine($"Epoch [{i}]: best {bestOfGeneration:F4} avg {LastAverageFitness:F4}");
                UpdateStagnation(bestOfGeneration);

                if (isSolved != null && isSolved(bestOfGeneration))
                {
                    Console.WriteLine($"SOLVED at epoch {i} (best {bestOfGeneration:F4})");
                    break;
                }
            }
        }

        // Fitness of one pool on one sequential task (squared error + per-output bonus).
        // Shared by training and importance measurement so both score identically.
        public double SeqFitnessOf(NeuronPool pool, List<List<float>> stream, List<List<float>> expected)
        {
            double fitness = 0;
            var trace = RunSequence(pool, stream);

            for (int c = 0; c < trace.Count; c++)
            {
                for (int o = 0; o < expected[c].Count; o++)
                {
                    double diff = expected[c][o] - trace[c][o];
                    fitness += diff * diff;
                    if (Math.Abs(diff) < 0.5)
                        fitness -= 0.25;
                }
            }

            return fitness;
        }

        // replayTasks: mastered earlier tasks re-scored every generation (option D —
        // replay/forgetting penalty) so learning the current task cannot silently
        // erase them.
        public double TrainSeq(List<List<float>> stream, List<List<float>> expected,
            List<SeqTaskDef>? replayTasks = null, double replayWeight = 1.0)
        {
            // stochastic replay: sample which mastered tasks to re-score this
            // generation (deterministic per seed+generation); always keep the most
            // recent mastered task so it never starves
            List<SeqTaskDef>? sampled = replayTasks;
            if (replayTasks != null && replayTasks.Count > 0 && replaySampleFraction < 1.0f)
            {
                var rng = new Random(seed * 7919 + replayGeneration++);
                sampled = replayTasks.Where(_ => rng.NextSingle() < replaySampleFraction).ToList();
                if (sampled.Count == 0)
                    sampled.Add(replayTasks[replayTasks.Count - 1]);
            }

            int count = population.Count;
            var fitnesses = new double[count];

            if (useGpu && GpuEval.Available)
            {
                int maxOut = Math.Max(1, population.Max(p => p.ReadProbes.Count));
                var traces = GpuEval.EvalSeqBatch(population, stream);
                var replayTraces = sampled == null
                    ? null
                    : sampled.Select(rt => GpuEval.EvalSeqBatch(population, rt.Stream)).ToArray();

                Parallel.For(0, count, k =>
                {
                    double fitness = SeqFitnessFromTrace(traces, k, stream.Count, maxOut, expected);

                    if (replayTraces != null)
                    {
                        double replaySum = 0;
                        for (int r = 0; r < replayTraces.Length; r++)
                            replaySum += SeqFitnessFromTrace(replayTraces[r], k, sampled![r].Cycles, maxOut, sampled[r].Expected);
                        fitness += replayWeight * (replaySum / replayTraces.Length);
                    }

                    fitnesses[k] = fitness;
                });

                return Evolve(fitnesses);
            }

            Parallel.For(0, count, k =>
            {
                double fitness = SeqFitnessOf(population[k], stream, expected);

                if (sampled != null && sampled.Count > 0)
                {
                    // normalized replay: mean over sampled mastered tasks, so adding
                    // more replay tasks does not rescale the whole fitness landscape
                    double replaySum = 0;
                    foreach (var rt in sampled)
                        replaySum += SeqFitnessOf(population[k], rt.Stream, rt.Expected);
                    fitness += replayWeight * (replaySum / sampled.Count);
                }

                fitnesses[k] = fitness;
            });

            return Evolve(fitnesses);
        }

        // Same fitness math as SeqFitnessOf, but from a GPU-produced trace slice.
        public static double SeqFitnessFromTrace(float[] trace, int k, int cycles, int maxOut, List<List<float>> expected)
        {
            double fitness = 0;
            for (int c = 0; c < cycles; c++)
            {
                for (int o = 0; o < expected[c].Count; o++)
                {
                    double diff = expected[c][o] - trace[(k * cycles + c) * maxOut + o];
                    fitness += diff * diff;
                    if (Math.Abs(diff) < 0.5)
                        fitness -= 0.25;
                }
            }
            return fitness;
        }

        // Joint polish: every task contributes equally (mean fitness over all tasks),
        // letting one network settle into a solution that satisfies the whole
        // curriculum at once.
        public void TrainJointLoop(List<SeqTaskDef> tasks, int epochs, Func<double, bool>? isSolved = null)
        {
            for (int i = 0; i < epochs; i++)
            {
                int count = population.Count;
                var fitnesses = new double[count];

                Parallel.For(0, count, k =>
                {
                    double sum = 0;
                    foreach (var t in tasks)
                        sum += SeqFitnessOf(population[k], t.Stream, t.Expected);
                    fitnesses[k] = sum / tasks.Count;
                });

                double bestOfGeneration = Evolve(fitnesses);
                Console.WriteLine($"Epoch [{i}]: best {bestOfGeneration:F4} avg {LastAverageFitness:F4}");
                UpdateStagnation(bestOfGeneration);

                if (isSolved != null && isSolved(bestOfGeneration))
                {
                    Console.WriteLine($"SOLVED at epoch {i} (best {bestOfGeneration:F4})");
                    break;
                }
            }
        }

        /// <summary>
        /// Ablation importance (option A): for every connection, zero its weight,
        /// re-evaluate the mastered task, and record the fitness increase. Keyed by
        /// (fromIndex, toIndex); neuron indices are stable across DeepCopyPool.
        /// </summary>
        public Dictionary<(int from, int to), float> MeasureConnectionImportance(NeuronPool pool, List<List<float>> stream, List<List<float>> expected)
        {
            var map = new Dictionary<(int, int), float>();
            double baseline = SeqFitnessOf(pool, stream, expected);

            for (int i = 0; i < pool.NeuronSet.Count; i++)
            {
                foreach (var kv in pool.NeuronSet[i].Axon.ConnectedTo.ToList())
                {
                    float original = kv.Value.Weight;
                    kv.Value.Weight = 0f;
                    double ablated = SeqFitnessOf(pool, stream, expected);
                    kv.Value.Weight = original;

                    float importance = (float)Math.Max(0.0, ablated - baseline);
                    if (importance > 0f)
                        map[(i, kv.Key)] = importance;
                }
            }

            return map;
        }

        /// <summary>Applies an importance map (measured on the best pool) to a pool's
        /// matching connections; connections not in the map stay unlocked (0).</summary>
        public void ApplyImportanceMap(NeuronPool pool, Dictionary<(int from, int to), float> map)
        {
            for (int i = 0; i < pool.NeuronSet.Count; i++)
            {
                foreach (var kv in pool.NeuronSet[i].Axon.ConnectedTo)
                {
                    if (map.TryGetValue((i, kv.Key), out float imp))
                        kv.Value.Importance = imp;
                }
            }
        }

        // Control/rollout tasks: fitness is a score to MAXIMIZE (e.g. survival time),
        // so store it negated and minimize as usual.
        public void TrainControlLoop(Func<NeuronPool, double> scoreFn, int epochs, Func<double, bool>? isSolved = null)
        {
            for (int i = 0; i < epochs; i++)
            {
                double bestOfGeneration = TrainControl(scoreFn);
                Console.WriteLine($"Epoch [{i}]: best score {-bestOfGeneration:F1} avg {-LastAverageFitness:F1}");
                UpdateStagnation(bestOfGeneration);

                // fitness is the negated score, so solved means best <= -maxScore
                if (isSolved != null && isSolved(bestOfGeneration))
                {
                    Console.WriteLine($"SOLVED at epoch {i} (best score {-bestOfGeneration:F1})");
                    break;
                }
            }
        }

        public double TrainControl(Func<NeuronPool, double> scoreFn)
        {
            int count = population.Count;
            var fitnesses = new double[count];

            Parallel.For(0, count, k =>
            {
                fitnesses[k] = -scoreFn(population[k]);
            });

            return Evolve(fitnesses);
        }

        // Shared selection + breeding step. fitnesses: lower = better.
        private double Evolve(double[] fitnesses)
        {
            int count = fitnesses.Length;

            LastAverageFitness = fitnesses.Average();

            List<NeuronPool> oldGenerationList = new();
            foreach (int k in Enumerable.Range(0, count).OrderBy(k => fitnesses[k]))
            {
                oldGenerationList.Add(population[k]);
            }

            population.Clear();
            population.AddRange(GenerateNextGeneration(oldGenerationList));

            return fitnesses.Min();
        }

        private void UpdateStagnation(double best)
        {
            // improvement must be meaningful (>1%), not noise, to reset stagnation
            if (best < BestFitnessEver - Math.Max(1e-9, BestFitnessEver * 0.01))
            {
                BestFitnessEver = best;
                stagnationEpochs = 0;
                mutationsToMake = baseMutationsToMake;
                weightMutationMultiplier = baseWeightMutationMultiplier;
            }
            else
            {
                stagnationEpochs++;

                if (stagnationEpochs >= stagnationThreshold)
                {
                    stagnationEpochs = 0;
                    mutationsToMake = baseMutationsToMake * 4;
                    weightMutationMultiplier = baseWeightMutationMultiplier * 3f;
                    Console.WriteLine("  >> stagnation detected, boosting mutation <<");
                }
            }
        }

        public double Train(List<List<float>> inputs, List<List<float>> outputs)
        {

            int count = population.Count;
            var fitnesses = new double[count];

            if (useGpu && GpuEval.Available)
            {
                int maxOut = Math.Max(1, population.Max(p => p.ReadProbes.Count));

                for (int j = 0; j < inputs.Count; j++)
                {
                    var outs = GpuEval.EvalSampleBatch(population, inputs[j], runsToProcess);

                    Parallel.For(0, count, k =>
                    {
                        for (int i = 0; i < outputs[j].Count; i++)
                        {
                            double diff = outputs[j][i] - outs[k * maxOut + i];
                            fitnesses[k] += diff * diff;
                            if (Math.Abs(diff) < 0.5)
                                fitnesses[k] -= 0.25;
                        }
                    });
                }

                return Evolve(fitnesses);
            }

            // each pool is evaluated independently — safe to parallelize across the population
            Parallel.For(0, count, k =>
            {
                double fitness = 0;
                NeuronPool testPool = population[k];

                for (int j = 0; j < inputs.Count; j++)
                {
                    var actualOutput = RunSample(testPool, inputs[j]);

                    for (int i = 0; i < outputs[j].Count; i++)
                    {
                        double diff = outputs[j][i] - actualOutput[i];
                        fitness += diff * diff;
                        // bonus for a clearly correct output: gives gradient off the
                        // "constant 0.5" plateau that plain squared error gets stuck on
                        if (Math.Abs(diff) < 0.5)
                            fitness -= 0.25;
                    }
                }

                fitnesses[k] = fitness;
            });

            return Evolve(fitnesses);
        }

        // assumes sourcegeneration list is sorted by fitness with the fittest at index 0
        public List<NeuronPool> GenerateNextGeneration(List<NeuronPool> sourceGeneration)
        {

            List<NeuronPool> nextGeneration = new List<NeuronPool> ();

            if (sourceGeneration.Count == 0)
                return nextGeneration;

            int carriedOver = Math.Min(Math.Max(maxPopulationSize / 5, 1), sourceGeneration.Count);

            for (int i = 0; i < carriedOver; i++)
            {
                nextGeneration.Add(DeepCopyPool(sourceGeneration[i]));
            }

            int eliteCount = nextGeneration.Count;
            int leftToAdd = maxPopulationSize - eliteCount;

            // deep copy + mutation are independent per offspring — parallelize;
            // each offspring gets its own deterministic RNG (Random is not thread-safe)
            var offspring = new NeuronPool[leftToAdd];

            Parallel.For(0, leftToAdd, i =>
            {
                var rng = new Random(seed * 31 + i);
                NeuronPool parent = TournamentSelect(sourceGeneration, eliteCount, 3, rng);
                NeuronPool newPool = DeepCopyPool(parent);
                newPool.MutateConnections(rng, mutationsToMake, weightMutationMultiplier, deleteChance, addNeuronChance);
                offspring[i] = newPool;
            });

            nextGeneration.AddRange(offspring);

            return nextGeneration;
        }

        // sourceGeneration is sorted by fitness ascending, so the lowest index is the fittest
        private NeuronPool TournamentSelect(List<NeuronPool> sourceGeneration, int eliteCount, int tournamentSize, Random rng)
        {
            int bestIndex = rng.Next(eliteCount);

            for (int t = 1; t < tournamentSize; t++)
            {
                int candidate = rng.Next(eliteCount);
                if (candidate < bestIndex)
                    bestIndex = candidate;
            }

            return sourceGeneration[bestIndex];
        }

        public NeuronPool DeepCopyPool(NeuronPool currentPool)
        {
            NeuronPool newPool = new NeuronPool();
            newPool.maxPoolSize = currentPool.maxPoolSize;
            newPool.importanceLockLambda = currentPool.importanceLockLambda;
            newPool.MutationCounter = currentPool.MutationCounter;
            newPool.addedConnectionCounter = currentPool.addedConnectionCounter;
            newPool.removedConnectionCounter = currentPool.removedConnectionCounter;
            newPool.GenerationCounter = currentPool.GenerationCounter + 1;

            var copyMap = new Dictionary<INeuron, INeuron>(ReferenceEqualityComparer.Instance);

            foreach (var neuron in currentPool.NeuronSet)
            {
                INeuron copy;

                if (neuron is ProbeNeuron probe)
                {
                    copy = new ProbeNeuron { SquashOutput = probe.SquashOutput };
                }
                else if (neuron is BiasNeuron)
                {
                    copy = new BiasNeuron();
                }
                else if (neuron is ComputeNeuron)
                {
                    copy = new ComputeNeuron();
                }
                else if (neuron is MemoryNeuron)
                {
                    copy = new MemoryNeuron();
                }
                else
                {
                    continue;
                }

                copyMap[neuron] = copy;
                newPool.NeuronSet.Add(copy);
            }

            foreach (var probe in currentPool.ReadProbes)
            {
                newPool.ReadProbes.Add((ProbeNeuron)copyMap[probe]);
            }

            foreach (var probe in currentPool.ActivationProbes)
            {
                newPool.ActivationProbes.Add((ProbeNeuron)copyMap[probe]);
            }

            foreach (var neuron in currentPool.NeuronSet)
            {
                INeuron copy = copyMap[neuron];

                foreach (var connection in neuron.Axon.ConnectedTo)
                {
                    copy.Axon.ConnectTo(connection.Key, copyMap[connection.Value.Target], connection.Value.Weight);
                    copy.Axon.ConnectedTo[connection.Key].Importance = connection.Value.Importance;
                }
            }

            return newPool;
        }

    }
}
