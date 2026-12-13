namespace IAIBrainAI.Network
{
    /// <summary>
    /// A single weighted edge: target neuron + its own weight, so a neuron can
    /// route different strengths (and signs) to different targets.
    /// Importance is the continual-learning lock (option A): measured by ablation
    /// on a mastered task; high-importance connections resist mutation.
    /// </summary>
    internal class Connection
    {
        public INeuron Target;
        public float Weight;
        public float Importance;

        public Connection(INeuron target, float weight)
        {
            Target = target;
            Weight = weight;
        }
    }
}
