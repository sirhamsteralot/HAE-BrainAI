using IAIBrainAI.Network;

using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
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

        public double LastAverageFitness { get; private set; }
        public double BestFitnessEver { get; private set; } = double.MaxValue;

        private const int baseMutationsToMake = 100;
        private const float baseWeightMutationMultiplier = 1f;
        private const int stagnationThreshold = 25;
        private int stagnationEpochs = 0;

        Random random;

        public GeneticTrainer(NeuronPool initialPool, int? seed = null) {
            random = seed.HasValue ? new Random(seed.Value) : new Random();
            population = new List<NeuronPool>();
            population.Add(initialPool);
        }

        public void TrainLoop(List<List<float>> inputs, List<List<float>> outputs, int epochs)
        {

            if (inputs.Count != outputs.Count)
                throw new Exception("input count does not match output count for training!");

            for (int i = 0; i < epochs; i++)
            {
                double bestOfGeneration = Train(inputs, outputs);
                Console.WriteLine($"Epoch [{i}]: best {bestOfGeneration:F4} avg {LastAverageFitness:F4}");
                UpdateStagnation(bestOfGeneration);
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

        private void UpdateStagnation(double best)
        {
            if (best < BestFitnessEver - 1e-9)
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

            Dictionary<int, double> fitnesses= new();

            for (int k = 0; k < population.Count; k++)
            {
                double fitness = 0;
                NeuronPool testPool = population[k];

                for (int j = 0; j < inputs.Count; j++)
                {
                    List<float> testInputs = inputs[j];
                    List<float> expectedOutputs = outputs[j];

                    var actualOutput = RunSample(testPool, testInputs);

                    for (int i = 0; i < expectedOutputs.Count; i++)
                    {
                        double diff = expectedOutputs[i] - actualOutput[i];
                        fitness += diff * diff;
                    }
                }

                fitnesses[k] = fitness;
            }

            LastAverageFitness = fitnesses.Values.Average();

            var sortedFitni = fitnesses.OrderBy(x => x.Value);

            List<NeuronPool> oldGenerationList = new();
            foreach (var keyvaluePair in sortedFitni)
            {
                oldGenerationList.Add(population[keyvaluePair.Key]);
            }

            population.Clear();
            population.AddRange(GenerateNextGeneration(oldGenerationList));

            return sortedFitni.First().Value;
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

            for (int i = 0; i < leftToAdd; i++)
            {
                NeuronPool parent = TournamentSelect(sourceGeneration, eliteCount, 3);
                NeuronPool newPool = DeepCopyPool(parent);
                newPool.MutateConnections(random, mutationsToMake, weightMutationMultiplier, deleteChance);

                nextGeneration.Add(newPool);
            }

            return nextGeneration;
        }

        // sourceGeneration is sorted by fitness ascending, so the lowest index is the fittest
        private NeuronPool TournamentSelect(List<NeuronPool> sourceGeneration, int eliteCount, int tournamentSize)
        {
            int bestIndex = random.Next(eliteCount);

            for (int t = 1; t < tournamentSize; t++)
            {
                int candidate = random.Next(eliteCount);
                if (candidate < bestIndex)
                    bestIndex = candidate;
            }

            return sourceGeneration[bestIndex];
        }

        public NeuronPool DeepCopyPool(NeuronPool currentPool)
        {
            NeuronPool newPool = new NeuronPool();
            newPool.MutationCounter = currentPool.MutationCounter;
            newPool.addedConnectionCounter = currentPool.addedConnectionCounter;
            newPool.removedConnectionCounter = currentPool.removedConnectionCounter;
            newPool.GenerationCounter = currentPool.GenerationCounter + 1;

            var copyMap = new Dictionary<INeuron, INeuron>(ReferenceEqualityComparer.Instance);

            foreach (var neuron in currentPool.NeuronSet)
            {
                INeuron copy;

                if (neuron is ProbeNeuron)
                {
                    copy = new ProbeNeuron();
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

                copy.Axon.Weight = neuron.Axon.Weight;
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
                    copy.Axon.ConnectTo(connection.Key, copyMap[connection.Value]);
                }
            }

            return newPool;
        }

    }
}
