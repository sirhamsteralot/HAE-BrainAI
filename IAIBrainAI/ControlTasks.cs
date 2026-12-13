using IAIBrainAI.Network;

namespace IAIBrainAI
{
    /// <summary>
    /// Rollout-based control tasks. The network observes the state each cycle,
    /// emits an action through its read probes, and the score is the survival time.
    /// </summary>
    internal static class ControlTasks
    {
        public const int CartPoleMaxCycles = 500;

        // Classic cart-pole. State: [x, xdot, theta, thetadot].
        // Network input: normalized state (4 channels). Output: 1 channel, sign = force direction.
        public static double CartPoleScore(NeuronPool pool, int maxCycles = CartPoleMaxCycles)
        {
            const double gravity = 9.8;
            const double massCart = 1.0;
            const double massPole = 0.1;
            const double length = 0.5; // half pole length
            const double forceMag = 10.0;
            const double tau = 0.02;
            const double xThreshold = 2.4;
            const double thetaThreshold = 12.0 * Math.PI / 180.0;

            double totalMass = massCart + massPole;

            double x = 0.0, xDot = 0.0, theta = 0.02, thetaDot = 0.0;

            pool.Reset();

            int cycle = 0;
            for (; cycle < maxCycles; cycle++)
            {
                var input = new List<float>
                {
                    (float)Math.Clamp(x / xThreshold, -1, 1),
                    (float)Math.Clamp(xDot / 2.0, -1, 1),
                    (float)Math.Clamp(theta / thetaThreshold, -1, 1),
                    (float)Math.Clamp(thetaDot / 2.0, -1, 1),
                };

                pool.Activate(input);
                pool.PushNeurons();

                double action = pool.OutputSnapshot()[0] > 0 ? 1.0 : -1.0;
                double force = action * forceMag;

                double cosTheta = Math.Cos(theta);
                double sinTheta = Math.Sin(theta);

                double temp = (force + massPole * length * thetaDot * thetaDot * sinTheta) / totalMass;
                double thetaAcc = (gravity * sinTheta - cosTheta * temp)
                    / (length * (4.0 / 3.0 - massPole * cosTheta * cosTheta / totalMass));
                double xAcc = temp - massPole * length * thetaAcc * cosTheta / totalMass;

                x += tau * xDot;
                xDot += tau * xAcc;
                theta += tau * thetaDot;
                thetaDot += tau * thetaAcc;

                if (Math.Abs(x) > xThreshold || Math.Abs(theta) > thetaThreshold)
                    break;
            }

            return cycle;
        }
    }
}
