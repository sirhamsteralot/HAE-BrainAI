using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal struct ComputeNeuron : INeuron
    {
        public Axon Axon { get; init; }

        private const float epsilon = 0.1f;

        public float OutputValue { get; private set; }
        public bool Activated { get; private set; }
        private float pending;

        public ComputeNeuron()
        {
            Axon = new Axon();
        }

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
            float computedValue = inputValue > 0
                ? inputValue
                : epsilon * (MathF.Exp(inputValue / epsilon) - 1);

            OutputValue = Math.Clamp(0.5f * computedValue + 0.5f * OutputValue, -10f, 10f);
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
