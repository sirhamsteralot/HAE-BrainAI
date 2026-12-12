using IAIBrainAI.Network;

namespace IAIBrainAI
{
    internal class Program
    {
        static void Main(string[] args)
        {

            int poolSize = args.Length > 0 ? int.Parse(args[0]) : 10;
            int epochs = args.Length > 1 ? int.Parse(args[1]) : 100;

            Console.WriteLine($"IAIBRAINAI INITIALIZING! poolSize={poolSize} epochs={epochs}");

            int seed = 12311273;
            Random random = new Random(seed);

            var activationlist = new List<List<float>>
            {
                new List<float> { 1, 1 },
                new List<float> { 1, 0 },
                new List<float> { 0, 1 },
                new List<float> { 0, 0 },
            };
            var outputList = new List<List<float>> {
                new List<float> { 0 },
                new List<float> { 1 },
                new List<float> { 1 },
                new List<float> { 0 },
            };

            var neuronPool = new NeuronPool();
            neuronPool.InitializeTopology(poolSize);
            neuronPool.AddProbes(1, 2);
            neuronPool.RandomConnectionStep(random, 25);

            GeneticTrainer genTrain = new GeneticTrainer(neuronPool);

            genTrain.TrainLoop(activationlist, outputList, epochs);

            for (int i = 0; i < activationlist.Count; i++)
            {
                Console.WriteLine($"<===========================[ {i} ]===========================>");
                Console.Write($"Inputs: [ ");

                foreach (var input in activationlist[i])
                    Console.Write($"{input} ");

                Console.WriteLine("]");

                genTrain.population[0].Reset();
                genTrain.population[0].Activate(activationlist[i]);

                for (int j = 0; j < genTrain.runsToProcess; j++)
                {
                    genTrain.population[0].PushNeurons();
                }

                PrintOutputs(genTrain.population[0]);
            }
        }

        static void PrintOutputs(NeuronPool pool)
        {
            var outputSnapshot = pool.OutputSnapshot();
            for (int i = 0; i < outputSnapshot.Count; i++)
                Console.WriteLine($"outputvalue: {outputSnapshot[i]}");
        }
    }
}
