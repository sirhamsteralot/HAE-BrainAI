using ComputeSharp;
using IAIBrainAI.Network;

namespace IAIBrainAI
{
    /// <summary>
    /// Batched GPU evaluation of a whole population (ComputeSharp / DirectX 12).
    /// One thread per individual; each individual is a flattened CSR graph
    /// (per-neuron type + per-connection weight), rolled out cycle by cycle with
    /// the exact two-phase semantics of NeuronPool.PushNeurons:
    /// activate write probes -> push (buffer) -> commit (apply) -> snapshot reads.
    /// Device buffers are reused across calls (grown when needed); host arrays are
    /// uploaded with Buffer.CopyFrom. Falls back to CPU when no GPU is available
    /// (Available == false; callers keep the CPU path).
    /// </summary>
    internal static class GpuEval
    {
        private static GraphicsDevice? device;
        private static bool deviceChecked;

        public static bool Available
        {
            get
            {
                if (!deviceChecked)
                {
                    deviceChecked = true;
                    try { device = GraphicsDevice.GetDefault(); }
                    catch { device = null; }
                }
                return device != null;
            }
        }

        public static string? DeviceName => Available ? device!.Name : null;

        // neuron type codes
        private const int T_bias = 0, T_compute = 1, T_memory = 2, T_write = 3, T_read = 4;

        private static int TypeOf(INeuron n) => n switch
        {
            BiasNeuron => T_bias,
            ComputeNeuron => T_compute,
            MemoryNeuron => T_memory,
            _ when n is ProbeNeuron p && p.SquashOutput => T_read,
            _ => T_write,
        };

        // reused device buffers (grown on demand)
        private static ReadWriteBuffer<int>? indNBuf, csrOffBuf, indptrBuf, adjToBuf, typeBuf, wfBuf, rfBuf, actBuf;
        private static ReadWriteBuffer<float>? adjWBuf, inBuf, outBuf, pendBuf, traceBuf;

        private static void EnsureInt(ref ReadWriteBuffer<int>? buf, int len)
        {
            if (buf == null || buf.Length < len)
            {
                buf?.Dispose();
                buf = device!.AllocateReadWriteBuffer<int>(Math.Max(len, 1024));
            }
        }

        private static void EnsureFloat(ref ReadWriteBuffer<float>? buf, int len)
        {
            if (buf == null || buf.Length < len)
            {
                buf?.Dispose();
                buf = device!.AllocateReadWriteBuffer<float>(Math.Max(len, 1024));
            }
        }

        /// <summary>
        /// Evaluates the whole population on a sequential task.
        /// Returns trace[k * cycles * maxOut + c * maxOut + o].
        /// </summary>
        public static float[] EvalSeqBatch(List<NeuronPool> population, List<List<float>> stream)
        {
            if (!Available)
                throw new InvalidOperationException("no GPU available");

            int pop = population.Count;
            int cycles = stream.Count;
            int maxN = 1, maxIn = 1, maxOut = 1;
            foreach (var p in population)
            {
                maxN = Math.Max(maxN, p.NeuronSet.Count);
                maxIn = Math.Max(maxIn, p.ActivationProbes.Count);
                maxOut = Math.Max(maxOut, p.ReadProbes.Count);
            }

            // pass 1: connection counts -> CSR offsets
            var nPer = new int[pop];
            var connPer = new int[pop];
            Parallel.For(0, pop, k =>
            {
                var pool = population[k];
                nPer[k] = pool.NeuronSet.Count;
                int c = 0;
                foreach (var n in pool.NeuronSet)
                    c += n.Axon.ConnectedTo.Count;
                connPer[k] = c;
            });

            var indN = nPer;
            var csrOff = new int[pop];
            int indptrTotal = 0, connTotal = 0;
            for (int k = 0; k < pop; k++)
            {
                csrOff[k] = indptrTotal;
                indptrTotal += nPer[k] + 1;
                connTotal += connPer[k];
            }
            var connOff = new int[pop];
            {
                int acc = 0;
                for (int k = 0; k < pop; k++) { connOff[k] = acc; acc += connPer[k]; }
            }

            var indptrFlat = new int[indptrTotal];
            var adjToFlat = new int[connTotal];
            var adjWFlat = new float[connTotal];
            var typeFlat = new int[pop * maxN];
            var wfFlat = new int[pop * maxIn];
            var rfFlat = new int[pop * maxOut];
            for (int i = 0; i < wfFlat.Length; i++) wfFlat[i] = -1;
            for (int i = 0; i < rfFlat.Length; i++) rfFlat[i] = -1;

            // pass 2: fill CSR + types + probe indices (parallel per individual)
            Parallel.For(0, pop, k =>
            {
                var pool = population[k];
                int n = nPer[k];
                int csr = csrOff[k];
                int conn = connOff[k];
                indptrFlat[csr] = conn;

                var indexOf = new Dictionary<INeuron, int>(ReferenceEqualityComparer.Instance);
                for (int i = 0; i < n; i++)
                    indexOf[pool.NeuronSet[i]] = i;

                for (int i = 0; i < n; i++)
                {
                    typeFlat[k * maxN + i] = TypeOf(pool.NeuronSet[i]);
                    foreach (var kv in pool.NeuronSet[i].Axon.ConnectedTo)
                    {
                        adjToFlat[conn] = kv.Key;
                        adjWFlat[conn] = kv.Value.Weight;
                        conn++;
                    }
                    indptrFlat[csr + i + 1] = conn;
                }

                for (int j = 0; j < pool.ActivationProbes.Count; j++)
                    wfFlat[k * maxIn + j] = indexOf[pool.ActivationProbes[j]];
                for (int j = 0; j < pool.ReadProbes.Count; j++)
                    rfFlat[k * maxOut + j] = indexOf[pool.ReadProbes[j]];
            });

            // input stream, padded to maxIn
            var inFlat = new float[cycles * maxIn];
            for (int c = 0; c < cycles; c++)
                for (int j = 0; j < Math.Min(maxIn, stream[c].Count); j++)
                    inFlat[c * maxIn + j] = stream[c][j];

            var dev = device!;
            EnsureInt(ref indNBuf, pop);
            EnsureInt(ref csrOffBuf, pop);
            EnsureInt(ref indptrBuf, indptrTotal);
            EnsureInt(ref adjToBuf, connTotal);
            EnsureFloat(ref adjWBuf, connTotal);
            EnsureInt(ref typeBuf, pop * maxN);
            EnsureInt(ref wfBuf, pop * maxIn);
            EnsureInt(ref rfBuf, pop * maxOut);
            EnsureFloat(ref inBuf, cycles * maxIn);
            EnsureFloat(ref outBuf, pop * maxN);
            EnsureFloat(ref pendBuf, pop * maxN);
            EnsureInt(ref actBuf, pop * maxN);
            EnsureFloat(ref traceBuf, pop * cycles * maxOut);

            indNBuf!.CopyFrom(indN);
            csrOffBuf!.CopyFrom(csrOff);
            indptrBuf!.CopyFrom(indptrFlat);
            adjToBuf!.CopyFrom(adjToFlat);
            adjWBuf!.CopyFrom(adjWFlat);
            typeBuf!.CopyFrom(typeFlat);
            wfBuf!.CopyFrom(wfFlat);
            rfBuf!.CopyFrom(rfFlat);
            inBuf!.CopyFrom(inFlat);

            dev.For(pop, new SeqKernel(indNBuf!, csrOffBuf!, indptrBuf!, adjToBuf!, adjWBuf!, typeBuf!,
                wfBuf!, rfBuf!, inBuf!, outBuf!, pendBuf!, actBuf!, traceBuf!,
                maxN, maxIn, maxOut, cycles));

            var trace = new float[pop * cycles * maxOut];
            traceBuf!.CopyTo(trace);
            return trace;
        }

        /// <summary>
        /// Combinational eval: reset, hold the same input for `runs` cycles, read
        /// outputs. Returns out[k * maxOut + o].
        /// </summary>
        public static float[] EvalSampleBatch(List<NeuronPool> population, List<float> inputs, int runs)
        {
            var stream = new List<List<float>>(runs);
            for (int i = 0; i < runs; i++)
                stream.Add(inputs);
            var trace = EvalSeqBatch(population, stream);

            int pop = population.Count;
            int maxOut = Math.Max(1, population.Max(p => p.ReadProbes.Count));
            var result = new float[pop * maxOut];
            for (int k = 0; k < pop; k++)
                for (int j = 0; j < maxOut; j++)
                    result[k * maxOut + j] = trace[(k * runs + runs - 1) * maxOut + j];
            return result;
        }
    }

    [GeneratedComputeShaderDescriptor]
    [ThreadGroupSize(DefaultThreadGroupSizes.X)]
    internal readonly partial struct SeqKernel(
        ReadWriteBuffer<int> indN, ReadWriteBuffer<int> csrOff, ReadWriteBuffer<int> indptrFlat,
        ReadWriteBuffer<int> adjToFlat, ReadWriteBuffer<float> adjWFlat, ReadWriteBuffer<int> typeFlat,
        ReadWriteBuffer<int> wfFlat, ReadWriteBuffer<int> rfFlat, ReadWriteBuffer<float> inFlat,
        ReadWriteBuffer<float> outFlat, ReadWriteBuffer<float> pendFlat, ReadWriteBuffer<int> actFlat,
        ReadWriteBuffer<float> traceFlat,
        int maxN, int maxIn, int maxOut, int cycles) : IComputeShader
    {
        public void Execute()
        {
            int k = ThreadIds.X;
            int n = indN[k];
            int oBase = k * maxN;
            int csr = csrOff[k];

            // reset (bias outputs 1 and stays active)
            for (int i = 0; i < n; i++)
            {
                int t = typeFlat[oBase + i];
                outFlat[oBase + i] = t == 0 ? 1f : 0f;
                pendFlat[oBase + i] = 0f;
                actFlat[oBase + i] = t == 0 ? 1 : 0;
            }

            for (int c = 0; c < cycles; c++)
            {
                // Activate: write probes take the input directly (0.5 blend, clamp ±10)
                for (int j = 0; j < maxIn; j++)
                {
                    int wf = wfFlat[k * maxIn + j];
                    if (wf < 0) continue;
                    float input = inFlat[c * maxIn + j];
                    outFlat[oBase + wf] = Hlsl.Clamp(0.5f * input + 0.5f * outFlat[oBase + wf], -10f, 10f);
                    actFlat[oBase + wf] = 1;
                }

                // Phase 1: push committed values to targets' pending buffers
                for (int f = 0; f < n; f++)
                {
                    if (actFlat[oBase + f] == 0) continue;
                    float o = outFlat[oBase + f];
                    for (int e = indptrFlat[csr + f]; e < indptrFlat[csr + f + 1]; e++)
                        pendFlat[oBase + adjToFlat[e]] += o * adjWFlat[e];
                    // bias stays active forever; other neurons deactivate until next commit
                    actFlat[oBase + f] = typeFlat[oBase + f] == 0 ? 1 : 0;
                }

                // Phase 2: commit pending (one hop), per neuron type
                for (int i = 0; i < n; i++)
                {
                    int t = typeFlat[oBase + i];
                    if (t == 0) { actFlat[oBase + i] = 1; continue; } // bias ignores input, output stays 1
                    float p = pendFlat[oBase + i];
                    if (p == 0f) continue;
                    pendFlat[oBase + i] = 0f;
                    float v;
                    if (t == 1) // compute: softplus negatives, linear positives; 0.5 blend; clamp ±10
                    {
                        float comp = p > 0f ? p : 0.1f * (Hlsl.Exp(p / 0.1f) - 1f);
                        v = Hlsl.Clamp(0.5f * comp + 0.5f * outFlat[oBase + i], -10f, 10f);
                    }
                    else if (t == 2) // memory: identity, clamp ±10
                    {
                        v = Hlsl.Clamp(p, -10f, 10f);
                    }
                    else if (t == 4) // read probe: 0.5 blend through tanh
                    {
                        v = Hlsl.Tanh(0.5f * p + 0.5f * outFlat[oBase + i]);
                    }
                    else // write probe receiving input: 0.5 blend, clamp ±10
                    {
                        v = Hlsl.Clamp(0.5f * p + 0.5f * outFlat[oBase + i], -10f, 10f);
                    }
                    outFlat[oBase + i] = v;
                    actFlat[oBase + i] = 1;
                }

                // snapshot read probes
                for (int j = 0; j < maxOut; j++)
                {
                    int rf = rfFlat[k * maxOut + j];
                    traceFlat[(k * cycles + c) * maxOut + j] = rf < 0 ? 0f : outFlat[oBase + rf];
                }
            }
        }
    }
}
