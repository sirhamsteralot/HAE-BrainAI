namespace IAIBrainAI.Network
{
    /// <summary>
    /// A single weighted edge: target neuron + its own weight, so a neuron can
    /// route different strengths (and signs) to different targets.
    /// </summary>
    internal class Connection
    {
        public INeuron Target;
        public float Weight;

        public Connection(INeuron target, float weight)
        {
            Target = target;
            Weight = weight;
        }
    }
}
