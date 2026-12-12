using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal class NeuronPool
    {

        public int computeToMemoryRatio = 5;

        public const float MinWeight = -5f;
        public const float MaxWeight = 5f;

        public int addedConnectionCounter = 0;
        public int removedConnectionCounter = 0;
        public int MutationCounter = 0;
        public int GenerationCounter = 0;

        public bool DynamicallyAddProbes { get; set; }

        public List<INeuron> NeuronSet = new();
        public List<ProbeNeuron> ActivationProbes = new();
        public List<ProbeNeuron> ReadProbes = new();

        public void InitializeTopology(int PoolSize)
        {

            NeuronSet.Add(new BiasNeuron());

            for (int i = 0; i < PoolSize; i++)
            {
                if (i < (PoolSize / computeToMemoryRatio))
                    NeuronSet.Add(new MemoryNeuron());
                else
                    NeuronSet.Add(new ComputeNeuron());
            }
        }

        public void RandomConnectionStep(Random random, int connectionsToMake)
        {

            for (int i = 0; i < connectionsToMake; i++)
            {
                int connectFromIndex = random.Next(NeuronSet.Count);
                int connectToIndex = random.Next(NeuronSet.Count);

                if (connectFromIndex == connectToIndex)
                    continue;

                var axon = NeuronSet[connectFromIndex].Axon;
                axon.ConnectTo(connectToIndex, NeuronSet[connectToIndex]);
                axon.Weight = (random.NextSingle() * 2f) - 1f;
            }
        }

        /// <summary>
        ///
        /// </summary>
        /// <param name="random"></param>
        /// <param name="connectionsToMutate"> amount of connections to mutate </param>
        /// <param name="mutationDeviationMultiplier"> multiplier to the weight addition</param>
        /// <param name="mutateConnectedChance"> value between 0 and 1</param>
        public void MutateConnections(Random random, int connectionsToMutate, float mutationDeviationMultiplier, float mutateConnectedChance)
        {

            for (int i = 0; i < connectionsToMutate; i++)
            {
                MutationCounter++;

                int connectFromIndex = random.Next(NeuronSet.Count);
                var axon = NeuronSet[connectFromIndex].Axon;

                axon.Weight = Math.Clamp(
                    axon.Weight + mutationDeviationMultiplier * ((random.NextSingle() * 2) - 1f),
                    MinWeight, MaxWeight);

                int connectToIndex = random.Next(NeuronSet.Count);

                if (connectToIndex == connectFromIndex)
                    continue;

                if (random.NextSingle() < mutateConnectedChance)
                {
                    if (!axon.ConnectedTo.ContainsKey(connectToIndex))
                    {
                        addedConnectionCounter++;
                        axon.ConnectTo(connectToIndex, NeuronSet[connectToIndex]);
                    }
                    else
                    {
                        removedConnectionCounter++;
                        axon.ConnectedTo.Remove(connectToIndex);
                    }
                }

            }
        }

        /// <summary>
        /// Guarantees a signal path: every activation probe feeds every non-probe neuron,
        /// every non-probe neuron feeds every read probe. Weights are random and fully
        /// evolvable — this only ensures inputs can enter and outputs can leave the pool.
        /// </summary>
        public void ConnectProbesToPool(Random random)
        {
            foreach (var probe in ActivationProbes)
            {
                for (int i = 0; i < NeuronSet.Count; i++)
                {
                    if (NeuronSet[i] is ProbeNeuron)
                        continue;
                    probe.Axon.ConnectTo(i, NeuronSet[i]);
                    probe.Axon.Weight = (random.NextSingle() * 2f) - 1f;
                }
            }

            foreach (var readProbe in ReadProbes)
            {
                for (int i = 0; i < NeuronSet.Count; i++)
                {
                    if (NeuronSet[i] is ProbeNeuron)
                        continue;
                    NeuronSet[i].Axon.ConnectTo(NeuronSet.IndexOf(readProbe), readProbe);
                }
            }
        }

        public bool Activate(List<float> activations)
        {

            int count = Math.Min(ActivationProbes.Count, activations.Count);

            for (int i = 0; i < count; i++)
            {
                ActivationProbes[i].ActivationFunction(activations[i]);
            }

            if (!DynamicallyAddProbes || activations.Count <= ActivationProbes.Count)
                return false;

            for (int i = ActivationProbes.Count; i < activations.Count; i++)
            {
                var neuron = new ProbeNeuron();
                neuron.ActivationFunction(activations[i]);

                ActivationProbes.Add(neuron);
                NeuronSet.Add(neuron);
            }

            return true;
        }

        public void PushNeurons()
        {
            foreach (var neuron in NeuronSet)
            {
                neuron.PushValue();
            }
        }

        public void Reset()
        {
            foreach (var neuron in NeuronSet)
            {
                neuron.Reset();
            }
        }

        public void AddProbes(int readProbes, int writeProbes)
        {

            for (int i = 0; i < readProbes; i++)
            {
                var probeNeuron = new ProbeNeuron();
                ReadProbes.Add(probeNeuron);
                NeuronSet.Add(probeNeuron);
            }

            for (int i = 0; i < writeProbes; i++)
            {
                var probeNeuron = new ProbeNeuron();
                ActivationProbes.Add(probeNeuron);
                NeuronSet.Add(probeNeuron);
            }
        }

        public List<float> OutputSnapshot()
        {

            List<float> returnList = new();

            foreach (var probe in ReadProbes)
            {
                returnList.Add(probe.OutputValue);
            }

            return returnList;
        }
    }
}
