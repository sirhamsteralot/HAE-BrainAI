namespace IAIBrainAI
{
    internal class TaskDef
    {
        public string Name = "";
        public List<List<float>> Inputs = new();
        public List<List<float>> Outputs = new();

        public int InputCount => Inputs[0].Count;
        public int OutputCount => Outputs[0].Count;
    }

    /// <summary>
    /// Sequential task: a stream of input vectors (one per cycle) and the expected
    /// output vector at each cycle. The pool is reset once, then fed the stream.
    /// </summary>
    internal class SeqTaskDef
    {
        public string Name = "";
        public List<List<float>> Stream = new();
        public List<List<float>> Expected = new();

        public int InputCount => Stream[0].Count;
        public int OutputCount => Expected[0].Count;
        public int Cycles => Stream.Count;
    }

    internal static class Tasks
    {
        public static TaskDef Get(string name)
        {
            var all = All();
            var task = all.FirstOrDefault(t => t.Name == name);
            if (task == null)
                throw new Exception($"unknown task '{name}'. Available: {string.Join(", ", all.Select(t => t.Name))}");
            return task;
        }

        public static List<TaskDef> All() => new()
        {
            Bool2("xor", (a, b) => a ^ b),
            Bool2("xnor", (a, b) => 1 - (a ^ b)),
            Bool2("and", (a, b) => a & b),
            Bool2("or", (a, b) => a | b),
            Bool2("nand", (a, b) => 1 - (a & b)),
            Parity(3, "parity3"),
            HalfAdder(),
            FullAdder(),
            Mul2Bit(),
            Comparator(),
            Parity(4, "parity4"),
        };

        public static SeqTaskDef GetSeq(string name)
        {
            var all = AllSeq();
            var task = all.FirstOrDefault(t => t.Name == name);
            if (task == null)
                throw new Exception($"unknown seq task '{name}'. Available: {string.Join(", ", all.Select(t => t.Name))}");
            return task;
        }

        public static List<SeqTaskDef> AllSeq() => new()
        {
            Delay(2, "delay2"),
            TFlipFlop(),
            Detect101(),
            CountMod4(),
            PatternGen(),
            UpDownCounter(),
            SRlatch(),
            CopyTask(),
            // longer variants (24-25 cycles) for harder curricula
            DelayLong(4, "delay4", 24),
            Detect1010(),
            CountMod8(),
            CopyTask(12, "copy12"),
        };

        // ---------- Tier 3: memory / temporal tasks ----------

        private static SeqTaskDef Delay(int delay, string name)
        {
            var t = new SeqTaskDef { Name = name };
            int[] bits = { 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1 };
            for (int i = 0; i < bits.Length; i++)
            {
                t.Stream.Add(new List<float> { bits[i] });
                int d = i - delay >= 0 ? bits[i - delay] : 0;
                t.Expected.Add(new List<float> { d });
            }
            return t;
        }

        private static SeqTaskDef TFlipFlop()
        {
            var t = new SeqTaskDef { Name = "tflipflop" };
            int[] pulses = { 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1 };
            int state = 0;
            foreach (var p in pulses)
            {
                t.Stream.Add(new List<float> { p });
                if (p == 1) state ^= 1;
                t.Expected.Add(new List<float> { state });
            }
            return t;
        }

        private static SeqTaskDef Detect101()
        {
            var t = new SeqTaskDef { Name = "detect101" };
            int[] bits = { 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1 };
            for (int i = 0; i < bits.Length; i++)
            {
                t.Stream.Add(new List<float> { bits[i] });
                bool hit = i >= 2 && bits[i - 2] == 1 && bits[i - 1] == 0 && bits[i] == 1;
                t.Expected.Add(new List<float> { hit ? 1 : 0 });
            }
            return t;
        }

        private static SeqTaskDef CountMod4()
        {
            var t = new SeqTaskDef { Name = "countmod4" };
            int[] bits = { 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0 };
            int count = 0;
            int prev = 0;
            foreach (var b in bits)
            {
                t.Stream.Add(new List<float> { b });
                if (prev == 0 && b == 1) count = (count + 1) % 4;
                prev = b;
                t.Expected.Add(new List<float> { (count >> 1) & 1, count & 1 });
            }
            return t;
        }

        private static SeqTaskDef PatternGen()
        {
            var t = new SeqTaskDef { Name = "patterngen" };
            int[] pattern = { 1, 0, 1, 1 };
            for (int i = 0; i < 12; i++)
            {
                t.Stream.Add(new List<float> { 0 });
                t.Expected.Add(new List<float> { pattern[i % pattern.Length] });
            }
            return t;
        }

        // ---------- Longer variants (24-25 cycles) ----------

        private static readonly int[] LongBits = { 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1 };

        private static SeqTaskDef DelayLong(int delay, string name, int cycles)
        {
            var t = new SeqTaskDef { Name = name };
            for (int i = 0; i < cycles; i++)
            {
                t.Stream.Add(new List<float> { LongBits[i] });
                int d = i - delay >= 0 ? LongBits[i - delay] : 0;
                t.Expected.Add(new List<float> { d });
            }
            return t;
        }

        // 24 cycles, output 1 when the stream ends in pattern 1,0,1,0
        private static SeqTaskDef Detect1010()
        {
            var t = new SeqTaskDef { Name = "detect1010" };
            for (int i = 0; i < LongBits.Length; i++)
            {
                t.Stream.Add(new List<float> { LongBits[i] });
                bool hit = i >= 3 && LongBits[i - 3] == 1 && LongBits[i - 2] == 0 && LongBits[i - 1] == 1 && LongBits[i] == 0;
                t.Expected.Add(new List<float> { hit ? 1 : 0 });
            }
            return t;
        }

        // 24 cycles, count rising edges mod 8, outputs 3 bits (little-endian)
        private static SeqTaskDef CountMod8()
        {
            var t = new SeqTaskDef { Name = "countmod8" };
            int count = 0;
            int prev = 0;
            foreach (var b in LongBits)
            {
                t.Stream.Add(new List<float> { b });
                if (prev == 0 && b == 1) count = (count + 1) % 8;
                prev = b;
                t.Expected.Add(new List<float> { (count >> 2) & 1, (count >> 1) & 1, count & 1 });
            }
            return t;
        }

        // ---------- Tier 4: sequential machines ----------
        // Up/down counter: inputs [clock, direction]; on clock=1 the 2-bit state
        // increments (dir=1) or decrements (dir=0) mod 4.

        private static SeqTaskDef UpDownCounter()
        {
            var t = new SeqTaskDef { Name = "updown" };
            int[,] inputs = { { 1, 1 }, { 0, 1 }, { 1, 1 }, { 1, 0 }, { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 0, 0 }, { 1, 0 } };
            int state = 0;
            for (int i = 0; i < inputs.GetLength(0); i++)
            {
                int clk = inputs[i, 0], dir = inputs[i, 1];
                t.Stream.Add(new List<float> { clk, dir });
                if (clk == 1)
                    state = dir == 1 ? (state + 1) % 4 : (state + 3) % 4;
                t.Expected.Add(new List<float> { (state >> 1) & 1, state & 1 });
            }
            return t;
        }

        // ---------- Tier 7: open-ended ----------

        // NARX copy task: 2 input channels [data, delimiter]. Feed an n-bit sequence
        // (delimiter=0), then one delimiter cycle (delimiter=1), then n recall cycles
        // (all-zero input) during which the network must reproduce the sequence.
        private static SeqTaskDef CopyTask(int n = 8, string name = "copy")
        {
            var t = new SeqTaskDef { Name = name };
            int[] bits = { 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1 };

            for (int i = 0; i < n; i++)
            {
                t.Stream.Add(new List<float> { bits[i % bits.Length], 0 });
                t.Expected.Add(new List<float> { 0 });
            }

            t.Stream.Add(new List<float> { 0, 1 });
            t.Expected.Add(new List<float> { 0 });

            for (int i = 0; i < n; i++)
            {
                t.Stream.Add(new List<float> { 0, 0 });
                t.Expected.Add(new List<float> { bits[i % bits.Length] });
            }

            return t;
        }

        // SR latch: inputs [S, R]; Q follows: S=1 sets Q=1, R=1 resets Q=0,
        // both 0 holds. Outputs [Q, Qbar].

        private static SeqTaskDef SRlatch()
        {
            var t = new SeqTaskDef { Name = "srlatch" };
            int[,] inputs = { { 1, 0 }, { 0, 0 }, { 0, 1 }, { 0, 0 }, { 1, 0 }, { 0, 0 }, { 0, 1 }, { 1, 0 }, { 0, 0 }, { 0, 1 }, { 0, 0 }, { 1, 0 } };
            int q = 0;
            for (int i = 0; i < inputs.GetLength(0); i++)
            {
                int s = inputs[i, 0], r = inputs[i, 1];
                t.Stream.Add(new List<float> { s, r });
                if (s == 1) q = 1;
                else if (r == 1) q = 0;
                t.Expected.Add(new List<float> { q, 1 - q });
            }
            return t;
        }

        // ---------- Tier 1: single boolean functions ----------

        private static TaskDef Bool2(string name, Func<int, int, int> f)
        {
            var t = new TaskDef { Name = name };
            foreach (var a in new[] { 0, 1 })
                foreach (var b in new[] { 0, 1 })
                {
                    t.Inputs.Add(new List<float> { a, b });
                    t.Outputs.Add(new List<float> { f(a, b) });
                }
            return t;
        }

        private static TaskDef Parity(int bits, string name)
        {
            var t = new TaskDef { Name = name };
            int combos = 1 << bits;
            for (int c = 0; c < combos; c++)
            {
                var input = new List<float>();
                int parity = 0;
                for (int b = bits - 1; b >= 0; b--)
                {
                    int bit = (c >> b) & 1;
                    input.Add(bit);
                    parity ^= bit;
                }
                t.Inputs.Add(input);
                t.Outputs.Add(new List<float> { parity });
            }
            return t;
        }

        // ---------- Tier 2: multi-bit combinational logic ----------
        // Output convention: little-endian bit order (bit0 = LSB) unless noted.

        private static TaskDef HalfAdder()
        {
            var t = new TaskDef { Name = "halfadder" };
            foreach (var a in new[] { 0, 1 })
                foreach (var b in new[] { 0, 1 })
                {
                    int sum = a + b;
                    t.Inputs.Add(new List<float> { a, b });
                    t.Outputs.Add(new List<float> { sum & 1, (sum >> 1) & 1 });
                }
            return t;
        }

        private static TaskDef FullAdder()
        {
            var t = new TaskDef { Name = "fulladder" };
            foreach (var a in new[] { 0, 1 })
                foreach (var b in new[] { 0, 1 })
                    foreach (var cin in new[] { 0, 1 })
                    {
                        int sum = a + b + cin;
                        t.Inputs.Add(new List<float> { a, b, cin });
                        t.Outputs.Add(new List<float> { sum & 1, (sum >> 1) & 1 });
                    }
            return t;
        }

        private static TaskDef Mul2Bit()
        {
            var t = new TaskDef { Name = "mul2bit" };
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                {
                    int p = a * b;
                    t.Inputs.Add(new List<float> { (a >> 1) & 1, a & 1, (b >> 1) & 1, b & 1 });
                    t.Outputs.Add(new List<float> { (p >> 3) & 1, (p >> 2) & 1, (p >> 1) & 1, p & 1 });
                }
            return t;
        }

        private static TaskDef Comparator()
        {
            var t = new TaskDef { Name = "comparator" };
            for (int a = 0; a < 4; a++)
                for (int b = 0; b < 4; b++)
                {
                    t.Inputs.Add(new List<float> { (a >> 1) & 1, a & 1, (b >> 1) & 1, b & 1 });
                    t.Outputs.Add(new List<float> { a < b ? 1 : 0, a == b ? 1 : 0, a > b ? 1 : 0 });
                }
            return t;
        }
    }
}
