using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal class MemoryNeuron : INeuron
    {
        public Axon Axon { get; init; } = new();

        public float OutputValue { get; private set; }
        public bool Activated { get; private set; }
        private float pending;

        public void Accumulate(float value)
        {
            pending += value;
        }

        public void PushValue()
        {
            if (!Activated)
                return;

            foreach (var conn in Axon.ConnectedTo.Values)
            {
                conn.Target.Accumulate(OutputValue * conn.Weight);
            }

            Activated = false;
        }

        public void CommitPending()
        {
            if (pending == 0f)
                return;

            ActivationFunction(pending);
            pending = 0f;
        }

        public void ActivationFunction(float inputValue)
        {
            OutputValue = Math.Clamp(inputValue, -10f, 10f);
            Activated = true;
        }

        public void Reset()
        {
            OutputValue = 0f;
            Activated = false;
            pending = 0f;
        }
    }
}
