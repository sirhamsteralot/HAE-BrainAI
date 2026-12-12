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
