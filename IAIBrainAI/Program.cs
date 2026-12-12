using IAIBrainAI.Network;

namespace IAIBrainAI
{
    internal class Program
    {
        static void Main(string[] args)
        {

            string taskName = args.Length > 0 ? args[0] : "xor";
            int poolSize = args.Length > 1 ? int.Parse(args[1]) : 10;
            int epochs = args.Length > 2 ? int.Parse(args[2]) : 100;
            int runs = args.Length > 3 ? int.Parse(args[3]) : 5;
            int seed = args.Length > 4 ? int.Parse(args[4]) : 12311273;
            int connections = args.Length > 5 ? int.Parse(args[5]) : 25;
            int population = args.Length > 6 ? int.Parse(args[6]) : 250;

            var task = Tasks.Get(taskName);

            Console.WriteLine($"IAIBRAINAI task={task.Name} poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            Random random = new Random(seed);

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);
            neuronPool.AddProbes(task.OutputCount, task.InputCount);
            neuronPool.RandomConnectionStep(random, connections);

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;

            genTrain.TrainLoop(task.Inputs, task.Outputs, epochs);

            int pass = 0;
            for (int i = 0; i < task.Inputs.Count; i++)
            {
                Console.Write($"[{i}] in=[ ");
                foreach (var input in task.Inputs[i])
                    Console.Write($"{input} ");
                Console.Write("] out=[ ");

                var output = genTrain.RunSample(genTrain.population[0], task.Inputs[i]);
                bool samplePass = true;

                for (int o = 0; o < output.Count; o++)
                {
                    Console.Write($"{output[o]:F3} ");
                    if (Math.Abs(output[o] - task.Outputs[i][o]) > 0.5f)
                        samplePass = false;
                }

                Console.WriteLine($"] expected=[ {string.Join(' ', task.Outputs[i])} ] {(samplePass ? "OK" : "MISS")}");

                if (samplePass)
                    pass++;
            }

            Console.WriteLine(pass == task.Inputs.Count
                ? $"RESULT: PASS ({pass}/{task.Inputs.Count}) bestFitness={genTrain.BestFitnessEver:F4}"
                : $"RESULT: FAIL ({pass}/{task.Inputs.Count}) bestFitness={genTrain.BestFitnessEver:F4}");
        }
    }
}
