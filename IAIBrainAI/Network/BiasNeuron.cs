using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    /// <summary>
    /// Constant-1 source. Always active, pushes 1 * connection weight every cycle,
    /// ignores input and Reset. Gives the network an evolvable bias so it can output 1
    /// even when all inputs are 0 (e.g. XNOR on [0,0]).
    /// </summary>
    internal class BiasNeuron : INeuron
    {
        public Axon Axon { get; init; } = new();

        public float OutputValue => 1f;
        public bool Activated => true;

        public void Accumulate(float value)
        {
        }

        public void PushValue()
        {
            foreach (var conn in Axon.ConnectedTo.Values)
            {
                conn.Target.Accumulate(OutputValue * conn.Weight);
            }
        }

        public void CommitPending()
        {
        }

        public void ActivationFunction(float inputValue)
        {
        }

        public void Reset()
        {
        }
    }
}
