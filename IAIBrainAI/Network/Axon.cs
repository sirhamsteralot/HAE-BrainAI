using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal class Axon
    {
        public Dictionary<int, Connection> ConnectedTo { get; } = new();

        public void ConnectTo(int id, INeuron neuron, float weight)
        {
            ConnectedTo[id] = new Connection(neuron, weight);
        }
    }
}
