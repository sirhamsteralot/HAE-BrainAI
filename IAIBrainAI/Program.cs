using System.Globalization;
using IAIBrainAI.Network;

namespace IAIBrainAI
{
    internal class Program
    {
        static void Main(string[] args)
        {

            // usage: <task|seq:task|control:task|curriculum:t1,t2,...|brain:t1,t2,...> <poolSize> <epochs> <runs> <seed> <connections> <population> [seedCount] [addNeuronChance] [replaySampleFraction] [learnReplayWeight] [polishEpochFraction] [epochGrowthPerTask] [lockLambda] [useGpu]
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
            // default 1.0: measured that a low-replay "learn phase" lets new tasks damage
            // old ones (indirect interference); full replay from the start is safer
            float learnReplayWeight = args.Length > 10 ? float.Parse(args[10], CultureInfo.InvariantCulture) : 1f;
            float polishEpochFraction = args.Length > 11 ? float.Parse(args[11], CultureInfo.InvariantCulture) : 0.25f;
            float epochGrowthPerTask = args.Length > 12 ? float.Parse(args[12], CultureInfo.InvariantCulture) : 0f;
            float lockLambda = args.Length > 13 ? float.Parse(args[13], CultureInfo.InvariantCulture) : 4f;
            int useGpu = args.Length > 14 ? int.Parse(args[14]) : 0;

            int passCount = 0;

            for (int s = 0; s < seedCount; s++)
            {
                int runSeed = seed + s;
                Console.WriteLine($"===== RUN seed={runSeed} ({s + 1}/{seedCount}) =====");
                if (RunOnce(taskName, poolSize, epochs, runs, runSeed, connections, population, addNeuronChance, replaySampleFraction, learnReplayWeight, polishEpochFraction, epochGrowthPerTask, lockLambda, useGpu, out bool pass))
                    passCount++;
            }

            Console.WriteLine(seedCount > 1
                ? $"SWEEP RESULT: {passCount}/{seedCount} PASS"
                : "");
        }

        // returns true if the task passed; also writes the winning network on PASS
        static bool RunOnce(string taskName, int poolSize, int epochs, int runs, int seed, int connections, int population, float addNeuronChance, float replaySampleFraction, float learnReplayWeight, float polishEpochFraction, float epochGrowthPerTask, float lockLambda, int useGpu, out bool pass)
        {
            bool sequential = taskName.StartsWith("seq:");
            bool control = taskName.StartsWith("control:");
            bool curriculum = taskName.StartsWith("curriculum:");
            bool brain = taskName.StartsWith("brain:");

            if (taskName == "gpu-parity")
            {
                // CPU vs GPU batch eval on the same pool — must be bit-identical
                var rng = new Random(7);
                var pool = new NeuronPool();
                pool.InitializeTopology(8);
                pool.AddProbes(1, 1);
                pool.RandomConnectionStep(rng, 25);
                var task = Tasks.GetSeq("detect101");
                var cpuTrace = new GeneticTrainer(pool, 7).RunSequence(pool, task.Stream);
                var gpuTrace = GpuEval.EvalSeqBatch(new List<NeuronPool> { pool }, task.Stream);
                double maxDiff = 0;
                for (int c = 0; c < task.Cycles; c++)
                    for (int o = 0; o < 1; o++)
                        maxDiff = Math.Max(maxDiff, Math.Abs(cpuTrace[c][o] - gpuTrace[c * 1 + o]));
                Console.WriteLine($"gpu-parity: maxDiff={maxDiff:F9} over {task.Cycles} cycles (expect < 1e-4)");
                pass = maxDiff < 1e-4;
                return pass;
            }
            string bareName = taskName.Contains(':') ? taskName.Substring(taskName.IndexOf(':') + 1) : taskName;

            Console.WriteLine($"IAIBRAINAI task={taskName} poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            Random random = new Random(seed);

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);
            neuronPool.maxPoolSize = poolSize * 3;
            neuronPool.importanceLockLambda = lockLambda;

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;
            genTrain.addNeuronChance = addNeuronChance;
            genTrain.replaySampleFraction = replaySampleFraction;
            genTrain.useGpu = useGpu == 1;
            if (genTrain.useGpu)
                Console.WriteLine($"GPU eval: {(GpuEval.Available ? GpuEval.DeviceName : "unavailable, falling back to CPU")}");

            pass = false;

            if (curriculum)
            {
                pass = RunCurriculum(bareName.Split(','), poolSize, epochs, runs, seed, connections, population, addNeuronChance, replaySampleFraction, learnReplayWeight, polishEpochFraction, epochGrowthPerTask, lockLambda, useGpu);
                return pass;
            }

            if (brain)
            {
                pass = RunBrain(bareName.Split(','), poolSize, epochs, runs, seed, connections, population, addNeuronChance, useGpu);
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

        // Brain mode: one subpool ("expert") per task; the explicit task switch routes
        // input/output to the active subpool, so tasks cannot interfere by construction.
        // Each subpool is evolved solo on its own task. Mixed probe counts are allowed.
        static bool RunBrain(string[] names, int poolSize, int epochs, int runs, int seed, int connections, int population, float addNeuronChance, int useGpu)
        {
            var tasks = names.Select(n => Tasks.GetSeq(n.Trim())).ToList();
            Console.WriteLine($"IAIBRAINAI brain=[{string.Join(", ", tasks.Select(t => t.Name))}] subpools={tasks.Count} poolSize={poolSize} epochs={epochs} runs={runs} seed={seed}");

            var trainers = new List<GeneticTrainer>();

            for (int ti = 0; ti < tasks.Count; ti++)
            {
                var task = tasks[ti];
                var rng = new Random(seed * 31 + ti);
                var pool = new NeuronPool();
                pool.InitializeTopology(poolSize);
                pool.maxPoolSize = poolSize * 3;
                pool.AddProbes(task.OutputCount, task.InputCount);
                pool.RandomConnectionStep(rng, connections);

                var genTrain = new GeneticTrainer(pool, seed * 31 + ti);
                genTrain.runsToProcess = runs;
                genTrain.maxPopulationSize = population;
                genTrain.addNeuronChance = addNeuronChance;
                genTrain.useGpu = useGpu == 1;
                trainers.Add(genTrain);
            }

            if (useGpu == 1)
                Console.WriteLine($"GPU eval: {(GpuEval.Available ? GpuEval.DeviceName : "unavailable, falling back to CPU")}");

            for (int ti = 0; ti < tasks.Count; ti++)
            {
                var task = tasks[ti];
                Console.WriteLine($"===== brain subpool [{ti}] task {task.Name} =====");
                double solvedFitness = -0.25 * task.Cycles * task.OutputCount + 0.001;
                trainers[ti].TrainSeqLoop(task.Stream, task.Expected, epochs, f => f <= solvedFitness);
            }

            // evaluate every task on its own subpool
            int totalOk = 0, totalCycles = 0;
            bool allPass = true;

            for (int ti = 0; ti < tasks.Count; ti++)
            {
                var task = tasks[ti];
                var trace = trainers[ti].RunSequence(trainers[ti].population[0], task.Stream);
                int ok = CountOkCycles(trace, task.Expected);
                Console.WriteLine($"[{task.Name}] RESULT: {ok}/{task.Cycles} bestFitness={trainers[ti].BestFitnessEver:F4}");
                totalOk += ok;
                totalCycles += task.Cycles;
                if (ok != task.Cycles)
                    allPass = false;
            }

            Console.WriteLine(allPass
                ? $"BRAIN RESULT: PASS ({totalOk}/{totalCycles} cycles across {tasks.Count} subpools)"
                : $"BRAIN RESULT: FAIL ({totalOk}/{totalCycles} cycles across {tasks.Count} subpools)");

            if (allPass)
            {
                for (int ti = 0; ti < tasks.Count; ti++)
                {
                    string path = $"best_brain_{tasks[ti].Name}_seed{seed}.net";
                    trainers[ti].population[0].Save(path);
                }
                Console.WriteLine($"saved {tasks.Count} winning subpools to best_brain_<task>_seed{seed}.net");
            }

            return allPass;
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
        static bool RunCurriculum(string[] names, int poolSize, int epochs, int runs, int seed, int connections, int population, float addNeuronChance, float replaySampleFraction, float learnReplayWeight, float polishEpochFraction, float epochGrowthPerTask, float lockLambda, int useGpu)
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
            neuronPool.importanceLockLambda = lockLambda;

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool, seed);
            genTrain.runsToProcess = runs;
            genTrain.maxPopulationSize = population;
            genTrain.addNeuronChance = addNeuronChance;
            genTrain.replaySampleFraction = replaySampleFraction;
            genTrain.useGpu = useGpu == 1;
            if (genTrain.useGpu)
                Console.WriteLine($"GPU eval: {(GpuEval.Available ? GpuEval.DeviceName : "unavailable, falling back to CPU")}");

            neuronPool.AddProbes(tasks[0].OutputCount, tasks[0].InputCount);
            neuronPool.RandomConnectionStep(random, connections);

            var mastered = new List<SeqTaskDef>();

            const double learnEpochFraction = 0.6; // first 60% of a task's epochs = learn phase

            for (int ti = 0; ti < tasks.Count; ti++)
            {
                var task = tasks[ti];
                // later tasks get more epochs — they are trained under accumulated
                // replay pressure and are the usual stall point
                int taskEpochs = (int)(epochs * (1.0 + epochGrowthPerTask * ti));
                Console.WriteLine($"===== curriculum task [{ti}] {task.Name} (epochs {taskEpochs}, replay: {(mastered.Count == 0 ? "none" : string.Join(", ", mastered.Select(m => m.Name)))}) =====");

                double solvedTask = -0.25 * task.Cycles * task.OutputCount + 0.001;
                double solvedReplayMean = mastered.Count > 0
                    ? mastered.Average(m => -0.25 * m.Cycles * m.OutputCount + 0.001)
                    : 0;
                var replay = mastered.Count > 0 ? mastered : null;

                if (replay == null)
                {
                    // first task: no replay yet, plain training for the full epochs
                    genTrain.TrainSeqLoop(task.Stream, task.Expected, taskEpochs, f => f <= solvedTask, null, 1.0);
                }
                else
                {
                    // Phase A — learn the new task with low replay weight (undiluted signal)
                    int learnEpochs = (int)(taskEpochs * learnEpochFraction);
                    int consolidateEpochs = taskEpochs - learnEpochs;
                    Console.WriteLine($"--- phase A: learn ({learnEpochs} epochs, replayWeight {learnReplayWeight}) ---");
                    genTrain.TrainSeqLoop(task.Stream, task.Expected, learnEpochs,
                        f => f <= solvedTask + learnReplayWeight * solvedReplayMean, replay, learnReplayWeight);

                    // Phase B — consolidate with full replay weight
                    Console.WriteLine($"--- phase B: consolidate ({consolidateEpochs} epochs, replayWeight 1.0) ---");
                    genTrain.TrainSeqLoop(task.Stream, task.Expected, consolidateEpochs,
                        f => f <= solvedTask + solvedReplayMean, replay, 1.0);
                }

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
                        Console.WriteLine($"task '{task.Name}' not solved within {taskEpochs} epochs — no locking applied");
                    }
                }

                mastered.Add(task);
            }

            // Joint polish: train on the mean fitness of ALL tasks so one network
            // settles into satisfying the whole curriculum at once
            int polishEpochs = (int)(epochs * polishEpochFraction);
            if (polishEpochs > 0)
            {
                Console.WriteLine($"===== joint polish over {tasks.Count} tasks ({polishEpochs} epochs) =====");
                double solvedAll = tasks.Average(t => -0.25 * t.Cycles * t.OutputCount + 0.001);
                genTrain.TrainJointLoop(tasks, polishEpochs, f => f <= solvedAll);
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
