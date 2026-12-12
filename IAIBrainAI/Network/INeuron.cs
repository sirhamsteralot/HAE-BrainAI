using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal interface INeuron
    {
        public Axon Axon { get; }
        public bool Activated { get;}
        public float OutputValue { get; }

        /// <summary>Phase 1: buffer an incoming signal.</summary>
        public void Accumulate(float value);
        /// <summary>Phase 1: send OutputValue * connection weight to all targets.</summary>
        public void PushValue();
        /// <summary>Phase 2: apply the buffered input (one hop per cycle).</summary>
        public void CommitPending();
        /// <summary>Directly set the neuron's value (used for input probes).</summary>
        public void ActivationFunction(float inputValue);
        public void Reset();
    }
}
