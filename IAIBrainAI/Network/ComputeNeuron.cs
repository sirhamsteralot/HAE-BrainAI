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

        public ComputeNeuron()
        {
            Axon = new Axon();
        }

        public void PushValue()
        {
            if (!Activated)
                return;

            foreach (INeuron neuron in Axon.ConnectedTo.Values)
            {
                neuron.ActivationFunction(OutputValue * Axon.Weight);
                Activated = false;
            }
        }

        public void ActivationFunction(float inputValue)
        {
            float computedValue = inputValue > 0
                ? inputValue
                : epsilon * (MathF.Exp(inputValue / epsilon) - 1);

            OutputValue = Math.Clamp(0.1f * computedValue + 0.9f * OutputValue, -10f, 10f);
            Activated = true;
        }

        public void Reset()
        {
            OutputValue = 0f;
            Activated = false;
        }
    }
}
