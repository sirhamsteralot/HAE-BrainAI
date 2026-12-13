using System.Globalization;
using IAIBrainAI.Network;

namespace IAIBrainAI
{
    internal class Program
    {
        static void Main(string[] args)
        {

            // usage: <task|seq:task|control:task|curriculum:t1,t2,...> <poolSize> <epochs> <runs> <seed> <connections> <population> [seedCount] [addNeuronChance] [replaySampleFraction]
            string taskName = args.Length > 0 ? args[0] : "xor";
            int poolSize = args.Length > 1 ? int.Parse(args[1]) : 10;
            int epochs = args.Length > 2 ? int.Parse(args[2]) : 100;
            int runs = args.Length > 3 ? int.Parse(args[3]) : 5;
            int seed = args.Length > 4 ? int.Parse(args[4]) : 12311273;
            int connections = args.Length > 5 ? int.Parse(args[5]) : 25;
            int population = args.Length > 6 ? int.Parse(args[6]) : 250;
            int seedCount = args.Length > 7 ? int.Parse(args[7]) : 1;
            float addNeuronChance = args.Length > 8 ? float.Parse(args[8], CultureInfo.InvariantCulture) : 0f;
            float replaySampleFraction = args.Length > 9 ? float.Parse(args[9], CultureInfo.InvariantCulture) : 1f;

            int passCount = 0;

            for (int s = 0; s < seedCount; s++)
            {
                int runSeed = seed + s;
                Console.WriteLine($"===== RUN seed={runSeed} ({s + 1}/{seedCount}) =====");
                if (RunOnce(taskName, poolSize, epochs, runs, runSeed, connections, population, addNeuronChance, replaySampleFraction, out bool pass))
                    passCount++;
            }

            Console.WriteLine(seedCount > 1
                ? $"SWEEP RESULT: {passCount}/{seedCount} PASS"
                : "");
        }

        // returns true if the task passed; also writes the winning network on PASS
        static bool RunOnce(string taskName, int poolSize, int epochs, int runs, int seed, int connections, int population, float addNeuronChance, float replaySampleFraction, out bool pass)
        {
            bool sequential = taskName.StartsWith("seq:");
            bool control = taskName.StartsWith("control:");
            bool curriculum = taskName.StartsWith("curriculum:");
            string bareName = taskName.Contains(':') ? taskName.Substring(taskName.IndexOf(':') + 1) : taskName;

            Console.WriteLine($"IAIBRAINAI task={taskName} poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            Random random = new Random(seed);

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);
            neuronPool.maxPoolSize = poolSize * 3;

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;
            genTrain.addNeuronChance = addNeuronChance;
            genTrain.replaySampleFraction = replaySampleFraction;

            pass = false;

            if (curriculum)
            {
                pass = RunCurriculum(bareName.Split(','), poolSize, epochs, runs, seed, connections, population, addNeuronChance, replaySampleFraction);
                return pass;
            }

            if (sequential)
            {
                var task = Tasks.GetSeq(bareName);
                neuronPool.AddProbes(task.OutputCount, task.InputCount);
                neuronPool.RandomConnectionStep(random, connections);

                // all outputs correct => fitness = -0.25 per output (+ tiny squared error)
                double solvedFitness = -0.25 * task.Cycles * task.OutputCount + 0.001;
                genTrain.TrainSeqLoop(task.Stream, task.Expected, epochs, f => f <= solvedFitness);

                var trace = genTrain.RunSequence(genTrain.population[0], task.Stream);

                int ok = 0;
                for (int c = 0; c < task.Cycles; c++)
                {
                    bool cycleOk = true;
                    for (int o = 0; o < trace[c].Count; o++)
                        if (Math.Abs(trace[c][o] - task.Expected[c][o]) > 0.5f)
                            cycleOk = false;

                    Console.WriteLine($"cycle [{c}] in=[ {string.Join(' ', task.Stream[c])} ] out=[ {string.Join(' ', trace[c].Select(v => v.ToString("F3")))} ] expected=[ {string.Join(' ', task.Expected[c])} ] {(cycleOk ? "OK" : "MISS")}");
                    if (cycleOk) ok++;
                }

                pass = ok == task.Cycles;
                Console.WriteLine(pass
                    ? $"RESULT: PASS ({ok}/{task.Cycles}) bestFitness={genTrain.BestFitnessEver:F4}"
                    : $"RESULT: FAIL ({ok}/{task.Cycles}) bestFitness={genTrain.BestFitnessEver:F4}");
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
                pass = survival >= maxCycles;
                Console.WriteLine($"RESULT: survival {survival:F0}/{maxCycles} bestEver {-genTrain.BestFitnessEver:F0} " +
                    (pass ? "PASS" : "FAIL"));
            }
            else
            {
                var task = Tasks.Get(bareName);
                neuronPool.AddProbes(task.OutputCount, task.InputCount);
                neuronPool.RandomConnectionStep(random, connections);

                double solvedFitness = -0.25 * task.Inputs.Count * task.OutputCount + 0.001;
                genTrain.TrainLoop(task.Inputs, task.Outputs, epochs, f => f <= solvedFitness);

                int ok = 0;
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
                        ok++;
                }

                pass = ok == task.Inputs.Count;
                Console.WriteLine(pass
                    ? $"RESULT: PASS ({ok}/{task.Inputs.Count}) bestFitness={genTrain.BestFitnessEver:F4}"
                    : $"RESULT: FAIL ({ok}/{task.Inputs.Count}) bestFitness={genTrain.BestFitnessEver:F4}");
            }

            if (pass)
            {
                string path = $"best_{bareName}_seed{seed}.net";
                genTrain.population[0].Save(path);
                Console.WriteLine($"saved winning network to {path}");
            }

            return pass;
        }

        // Number of cycles where every output is within 0.5 of expected (the PASS rule).
        static int CountOkCycles(List<List<float>> trace, List<List<float>> expected)
        {
            int ok = 0;
            for (int c = 0; c < trace.Count; c++)
            {
                bool cycleOk = true;
                for (int o = 0; o < trace[c].Count; o++)
                    if (Math.Abs(trace[c][o] - expected[c][o]) > 0.5f)
                        cycleOk = false;
                if (cycleOk) ok++;
            }
            return ok;
        }

        // Curriculum mode: train seq tasks in order with an explicit task switch.
        // After each task is mastered, its connections are importance-locked (option A)
        // and the task is replayed in the fitness while later tasks train (option D).
        // At the end every task is re-evaluated on the final network = forgetting metric.
        static bool RunCurriculum(string[] names, int poolSize, int epochs, int runs, int seed, int connections, int population, float addNeuronChance, float replaySampleFraction)
        {
            var tasks = names.Select(n => Tasks.GetSeq(n.Trim())).ToList();

            foreach (var t in tasks)
            {
                if (t.InputCount != tasks[0].InputCount || t.OutputCount != tasks[0].OutputCount)
                    throw new Exception($"curriculum tasks must share probe counts: '{t.Name}' is {t.InputCount}->{t.OutputCount} but '{tasks[0].Name}' is {tasks[0].InputCount}->{tasks[0].OutputCount}");
            }

            Console.WriteLine($"IAIBRAINAI curriculum=[{string.Join(", ", tasks.Select(t => t.Name))}] poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            Random random = new Random(seed);

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);
            neuronPool.maxPoolSize = poolSize * 3;

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;
            genTrain.addNeuronChance = addNeuronChance;
            genTrain.replaySampleFraction = replaySampleFraction;

            neuronPool.AddProbes(tasks[0].OutputCount, tasks[0].InputCount);
            neuronPool.RandomConnectionStep(random, connections);

            const double replayWeight = 1.0;
            var mastered = new List<SeqTaskDef>();

            for (int ti = 0; ti < tasks.Count; ti++)
            {
                var task = tasks[ti];
                Console.WriteLine($"===== curriculum task [{ti}] {task.Name} (replay: {(mastered.Count == 0 ? "none" : string.Join(", ", mastered.Select(m => m.Name)))}) =====");

                double solvedFitness = -0.25 * task.Cycles * task.OutputCount + 0.001;
                foreach (var m in mastered)
                    solvedFitness += replayWeight * (-0.25 * m.Cycles * m.OutputCount + 0.001);

                genTrain.TrainSeqLoop(task.Stream, task.Expected, epochs, f => f <= solvedFitness,
                    mastered.Count > 0 ? mastered : null, replayWeight);

                // PASS rule (all cycles within 0.5), same as final eval — the strict
                // solvedFitness above only drives early stopping, not the lock decision
                var checkTrace = genTrain.RunSequence(genTrain.population[0], task.Stream);
                bool solved = CountOkCycles(checkTrace, task.Expected) == task.Cycles;

                // lock the connections that implement the just-mastered task (option A);
                // only a solved task gets locked, otherwise we would freeze noise
                if (ti < tasks.Count - 1)
                {
                    if (solved)
                    {
                        var map = genTrain.MeasureConnectionImportance(genTrain.population[0], task.Stream, task.Expected);
                        foreach (var p in genTrain.population)
                            genTrain.ApplyImportanceMap(p, map);
                        Console.WriteLine($"locked {map.Count} connections for task '{task.Name}' (lambda={neuronPool.importanceLockLambda})");
                    }
                    else
                    {
                        Console.WriteLine($"task '{task.Name}' not solved within {epochs} epochs — no locking applied");
                    }
                }

                mastered.Add(task);
            }

            // forgetting metric: re-evaluate every task on the final network
            int totalOk = 0, totalCycles = 0;
            bool allPass = true;

            foreach (var task in tasks)
            {
                var trace = genTrain.RunSequence(genTrain.population[0], task.Stream);
                int ok = 0;

                for (int c = 0; c < task.Cycles; c++)
                {
                    bool cycleOk = true;
                    for (int o = 0; o < trace[c].Count; o++)
                        if (Math.Abs(trace[c][o] - task.Expected[c][o]) > 0.5f)
                            cycleOk = false;

                    Console.WriteLine($"[{task.Name}] cycle [{c}] in=[ {string.Join(' ', task.Stream[c])} ] out=[ {string.Join(' ', trace[c].Select(v => v.ToString("F3")))} ] expected=[ {string.Join(' ', task.Expected[c])} ] {(cycleOk ? "OK" : "MISS")}");
                }

                ok = CountOkCycles(trace, task.Expected);
                Console.WriteLine($"[{task.Name}] RESULT: {ok}/{task.Cycles}");
                totalOk += ok;
                totalCycles += task.Cycles;
                if (ok != task.Cycles)
                    allPass = false;
            }

            Console.WriteLine(allPass
                ? $"CURRICULUM RESULT: PASS ({totalOk}/{totalCycles} cycles across {tasks.Count} tasks, final pool {genTrain.population[0].NeuronSet.Count} neurons) bestFitness={genTrain.BestFitnessEver:F4}"
                : $"CURRICULUM RESULT: FAIL ({totalOk}/{totalCycles} cycles across {tasks.Count} tasks, final pool {genTrain.population[0].NeuronSet.Count} neurons) bestFitness={genTrain.BestFitnessEver:F4}");

            if (allPass)
            {
                string path = $"best_curriculum_{string.Join("+", names.Select(n => n.Trim()))}_seed{seed}.net";
                genTrain.population[0].Save(path);
                Console.WriteLine($"saved winning network to {path}");
            }

            return allPass;
        }
    }
}
