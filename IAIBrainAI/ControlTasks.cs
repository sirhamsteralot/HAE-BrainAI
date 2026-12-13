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

        public const int DoublePendulumMaxCycles = 1000;

        // Free double pendulum, point masses m1=m2=l1=l2=1, g=9.8. Angles measured from
        // the downward hanging position, so upright = PI. Torque u applied at the
        // shoulder joint (joint 1). Score = cycles survived near upright.
        // Network input: normalized [th1-pi, th2-pi, dth1, dth2]. Output: 1 channel,
        // already tanh-bounded to [-1,1], scaled by torque magnitude.
        public static double DoublePendulumScore(NeuronPool pool, int maxCycles = DoublePendulumMaxCycles)
        {
            const double g = 9.8;
            const double tau = 0.02;
            const double torqueMag = 25.0;
            const double angleThreshold = 1.0; // rad from upright

            double th1 = Math.PI + 0.05, th2 = Math.PI - 0.05;
            double dth1 = 0.0, dth2 = 0.0;

            pool.Reset();

            int cycle = 0;
            for (; cycle < maxCycles; cycle++)
            {
                var input = new List<float>
                {
                    (float)Math.Clamp((th1 - Math.PI) / angleThreshold, -1, 1),
                    (float)Math.Clamp((th2 - Math.PI) / angleThreshold, -1, 1),
                    (float)Math.Clamp(dth1 / 4.0, -1, 1),
                    (float)Math.Clamp(dth2 / 4.0, -1, 1),
                };

                pool.Activate(input);
                pool.PushNeurons();

                double u = Math.Clamp(pool.OutputSnapshot()[0], -1.0, 1.0) * torqueMag;

                double d = th1 - th2;
                double cosD = Math.Cos(d);
                double sinD = Math.Sin(d);

                // A [ddth1; ddth2] = b
                double det = 2.0 - cosD * cosD;
                double b1 = u - sinD * dth2 * dth2 - 2.0 * g * Math.Sin(th1);
                double b2 = sinD * dth1 * dth1 - g * Math.Sin(th2);
                double ddth1 = (b1 - cosD * b2) / det;
                double ddth2 = (2.0 * b2 - cosD * b1) / det;

                th1 += tau * dth1;
                dth1 += tau * ddth1;
                th2 += tau * dth2;
                dth2 += tau * ddth2;

                if (Math.Abs(th1 - Math.PI) > angleThreshold || Math.Abs(th2 - Math.PI) > angleThreshold)
                    break;
            }

            return cycle;
        }
    }
}
