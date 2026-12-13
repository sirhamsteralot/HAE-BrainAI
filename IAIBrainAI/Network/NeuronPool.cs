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

        /// <summary>Strength of the importance lock: mutation deviation/removal on a
        /// connection is scaled by 1/(1 + lambda * Importance).</summary>
        public float importanceLockLambda = 4f;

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

                NeuronSet[connectFromIndex].Axon.ConnectTo(
                    connectToIndex, NeuronSet[connectToIndex], (random.NextSingle() * 2f) - 1f);
            }

            EnsureProbeWiring(random);
        }

        /// <summary>
        /// Guarantees a sparse signal path: every activation probe gets at least 2
        /// outgoing and every read probe at least 2 incoming connections (random
        /// targets, random weights — fully evolvable afterwards).
        /// </summary>
        public void EnsureProbeWiring(Random random)
        {
            foreach (var probe in ActivationProbes)
            {
                int probeIndex = NeuronSet.IndexOf(probe);
                int guard = 0;

                while (probe.Axon.ConnectedTo.Count < 2 && guard++ < 100)
                {
                    int to = random.Next(NeuronSet.Count);
                    if (to == probeIndex || NeuronSet[to] is ProbeNeuron)
                        continue;
                    probe.Axon.ConnectTo(to, NeuronSet[to], (random.NextSingle() * 2f) - 1f);
                }
            }

            foreach (var readProbe in ReadProbes)
            {
                int readIndex = NeuronSet.IndexOf(readProbe);
                int incoming = NeuronSet.Count(n => n.Axon.ConnectedTo.ContainsKey(readIndex));
                int guard = 0;

                while (incoming < 2 && guard++ < 100)
                {
                    int from = random.Next(NeuronSet.Count);
                    if (from == readIndex || NeuronSet[from] is ProbeNeuron)
                        continue;
                    NeuronSet[from].Axon.ConnectTo(readIndex, readProbe, (random.NextSingle() * 2f) - 1f);
                    incoming++;
                }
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

                int connectToIndex = random.Next(NeuronSet.Count);

                if (connectToIndex == connectFromIndex)
                    continue;

                if (axon.ConnectedTo.TryGetValue(connectToIndex, out var conn))
                {
                    // importance-locked connections resist change: the gate scales both
                    // the weight deviation and the removal chance down toward zero
                    float gate = 1f / (1f + importanceLockLambda * conn.Importance);

                    conn.Weight = Math.Clamp(
                        conn.Weight + mutationDeviationMultiplier * gate * ((random.NextSingle() * 2) - 1f),
                        MinWeight, MaxWeight);

                    if (random.NextSingle() < mutateConnectedChance * gate)
                    {
                        axon.ConnectedTo.Remove(connectToIndex);
                        removedConnectionCounter++;
                    }
                }
                else if (random.NextSingle() < mutateConnectedChance)
                {
                    axon.ConnectTo(connectToIndex, NeuronSet[connectToIndex], (random.NextSingle() * 2f) - 1f);
                    addedConnectionCounter++;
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

        /// <summary>
        /// Two-phase update: every neuron pushes its committed value to its targets
        /// (buffered via Accumulate), then every neuron commits its buffered input.
        /// Exactly one hop per cycle, independent of neuron ordering.
        /// </summary>
        public void PushNeurons()
        {
            foreach (var neuron in NeuronSet)
            {
                neuron.PushValue();
            }

            foreach (var neuron in NeuronSet)
            {
                neuron.CommitPending();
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
                var probeNeuron = new ProbeNeuron { SquashOutput = true };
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

        /// <summary>
        /// Saves topology and weights as text: one line per neuron
        /// ("neuron &lt;index&gt; &lt;type&gt;"), one per connection
        /// ("conn &lt;from&gt; &lt;to&gt; &lt;weight&gt; &lt;importance&gt;").
        /// </summary>
        public void Save(string path)
        {
            var lines = new List<string>();

            for (int i = 0; i < NeuronSet.Count; i++)
            {
                string type = NeuronSet[i] switch
                {
                    BiasNeuron => "bias",
                    MemoryNeuron => "memory",
                    ComputeNeuron => "compute",
                    _ when ReadProbes.Contains((ProbeNeuron)NeuronSet[i]) => "read",
                    _ => "write",
                };
                lines.Add($"neuron {i} {type}");
            }

            for (int i = 0; i < NeuronSet.Count; i++)
            {
                foreach (var kv in NeuronSet[i].Axon.ConnectedTo)
                    lines.Add($"conn {i} {kv.Key} {kv.Value.Weight:F6} {kv.Value.Importance:F6}");
            }

            File.WriteAllLines(path, lines);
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
