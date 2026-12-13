using IAIBrainAI.Network;

namespace IAIBrainAI
{
    internal class Program
    {
        static void Main(string[] args)
        {

            // usage: <task|seq:task> <poolSize> <epochs> <runs> <seed> <connections> <population>
            string taskName = args.Length > 0 ? args[0] : "xor";
            int poolSize = args.Length > 1 ? int.Parse(args[1]) : 10;
            int epochs = args.Length > 2 ? int.Parse(args[2]) : 100;
            int runs = args.Length > 3 ? int.Parse(args[3]) : 5;
            int seed = args.Length > 4 ? int.Parse(args[4]) : 12311273;
            int connections = args.Length > 5 ? int.Parse(args[5]) : 25;
            int population = args.Length > 6 ? int.Parse(args[6]) : 250;

            bool sequential = taskName.StartsWith("seq:");
            bool control = taskName.StartsWith("control:");
            string bareName = taskName.Contains(':') ? taskName.Substring(taskName.IndexOf(':') + 1) : taskName;

            Console.WriteLine($"IAIBRAINAI task={taskName} poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            Random random = new Random(seed);

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;

            if (sequential)
            {
                var task = Tasks.GetSeq(bareName);
                neuronPool.AddProbes(task.OutputCount, task.InputCount);
                neuronPool.RandomConnectionStep(random, connections);

                // all outputs correct => fitness = -0.25 per output (+ tiny squared error)
                double solvedFitness = -0.25 * task.Cycles * task.OutputCount + 0.001;
                genTrain.TrainSeqLoop(task.Stream, task.Expected, epochs, f => f <= solvedFitness);

                var trace = genTrain.RunSequence(genTrain.population[0], task.Stream);

                int pass = 0;
                for (int c = 0; c < task.Cycles; c++)
                {
                    bool ok = true;
                    for (int o = 0; o < trace[c].Count; o++)
                        if (Math.Abs(trace[c][o] - task.Expected[c][o]) > 0.5f)
                            ok = false;

                    Console.WriteLine($"cycle [{c}] in=[ {string.Join(' ', task.Stream[c])} ] out=[ {string.Join(' ', trace[c].Select(v => v.ToString("F3")))} ] expected=[ {string.Join(' ', task.Expected[c])} ] {(ok ? "OK" : "MISS")}");
                    if (ok) pass++;
                }

                Console.WriteLine(pass == task.Cycles
                    ? $"RESULT: PASS ({pass}/{task.Cycles}) bestFitness={genTrain.BestFitnessEver:F4}"
                    : $"RESULT: FAIL ({pass}/{task.Cycles}) bestFitness={genTrain.BestFitnessEver:F4}");
            }
            else if (control)
            {
                Func<NeuronPool, double> scoreFn = bareName switch
                {
                    "cartpole" => pool => ControlTasks.CartPoleScore(pool),
                    "doublependulum" => pool => ControlTasks.DoublePendulumScore(pool),
                    _ => throw new Exception($"unknown control task '{bareName}'"),
                };

                const int inputCount = 4, outputCount = 1;
                neuronPool.AddProbes(outputCount, inputCount);
                neuronPool.RandomConnectionStep(random, connections);

                int maxCycles = bareName == "doublependulum"
                    ? ControlTasks.DoublePendulumMaxCycles
                    : ControlTasks.CartPoleMaxCycles;
                genTrain.TrainControlLoop(scoreFn, epochs, f => f <= -maxCycles);

                double survival = scoreFn(genTrain.population[0]);
                Console.WriteLine($"RESULT: survival {survival:F0}/{maxCycles} bestEver {-genTrain.BestFitnessEver:F0} " +
                    (survival >= maxCycles ? "PASS" : "FAIL"));
            }
            else
            {
                var task = Tasks.Get(bareName);
                neuronPool.AddProbes(task.OutputCount, task.InputCount);
                neuronPool.RandomConnectionStep(random, connections);

                double solvedFitness = -0.25 * task.Inputs.Count * task.OutputCount + 0.001;
                genTrain.TrainLoop(task.Inputs, task.Outputs, epochs, f => f <= solvedFitness);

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
}
