using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    /// <summary>
    /// Constant-1 source. Always active, always pushes 1 * weight, ignores input
    /// and Reset. Gives the network an evolvable bias so it can output 1 even when
    /// all inputs are 0 (e.g. XNOR on [0,0]).
    /// </summary>
    internal class BiasNeuron : INeuron
    {
        public Axon Axon { get; init; } = new();

        public float OutputValue => 1f;
        public bool Activated => true;

        public void ActivationFunction(float inputValue)
        {
        }

        public void PushValue()
        {
            foreach (INeuron neuron in Axon.ConnectedTo.Values)
            {
                neuron.ActivationFunction(OutputValue * Axon.Weight);
            }
        }

        public void Reset()
        {
        }
    }
}
