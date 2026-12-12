using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace IAIBrainAI.Network
{
    internal class ProbeNeuron : INeuron
    {
        public bool Accumulative = true;

        /// <summary>
        /// Read probes squash their output through tanh, sharpening mid-range values
        /// toward 0/1 so classification margins don't stay thin.
        /// </summary>
        public bool SquashOutput = false;

        public Axon Axon { get; init; } = new();
        public event Action<float>? ActivationCallback;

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
            ActivationCallback?.Invoke(inputValue);
            // fast leak (0.5) so read outputs commit to a value instead of
            // averaging toward a constant 0.5 plateau
            float blended = 0.5f * inputValue + 0.5f * OutputValue;
            OutputValue = SquashOutput
                ? MathF.Tanh(blended)
                : Math.Clamp(blended, -10f, 10f);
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
