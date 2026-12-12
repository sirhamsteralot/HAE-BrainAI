# Task progression for HAE-BrainAI (easiest → hardest)

Benchmark ladder for testing the evolved networks. Tier 1 is the current demo (XOR).
Tiers 3+ exercise the memory neurons and temporal dynamics; tiers 5+ may need input
normalization; tier 6+ needs a fitness change in `GeneticTrainer` (e.g. survival time
instead of output error).

## Tier 1 — Single boolean functions (current level)

1. **XOR** — 2 in → 1 out (current demo; solved at 5 neurons)
2. **XNOR** — inverted XOR (control: should be equally easy)
3. **AND / OR / NAND** — single-gate functions (trivial baselines)
4. **3-input XOR (parity-3)** — 3 in → 1 out; needs one more bit of capacity

## Tier 2 — Multi-bit combinational logic

5. **Half adder** — 2 in → 2 out (sum, carry); first multi-output task
6. **Full adder** — 3 in → 2 out (sum, carry); classic minimal test
7. **2-bit multiplier** — 4 in → 4 out
8. **Comparator** — 2×2 in → 3 out (a<b, a=b, a>b)
9. **4-bit parity** — 4 in → 1 out

## Tier 3 — Memory / temporal tasks (exercises MemoryNeuron)

10. **Delayed copy** — 1 in → 1 out, output = input from N pushes ago
11. **T flip-flop** — toggle output on each input pulse
12. **Sequence detector** — output 1 when input stream ends in pattern `1,0,1`
13. **Count pulses mod 4** — 1 in → 2 out, count rising edges modulo 4
14. **Repeating pattern generator** — no input, emit a fixed cycle (tests autonomous dynamics)

## Tier 4 — Small sequential machines

15. **2-bit up/down counter** — clock + direction → 2-bit state
16. **Tiny vending machine** — coin inputs, dispense when sum ≥ price, give change
17. **SR latch** — set/reset inputs → Q and Q̄ outputs (bistability test)

## Tier 5 — Continuous / analog tasks

18. **Sine approximator** — input phase t → sin(t), a few sample points
19. **Moving average** — stream of values → smoothed output
20. **1-step prediction** — predict next value of a simple series (e.g. Fibonacci mod 2)

## Tier 6 — Control / classic RL benchmarks

21. **Cart-pole (discrete)** — 4 state floats → 1 action; fitness = survival time
22. **Acrobot** — harder underactuated swing-up
23. **Mountain car** — continuous state, sparse reward (hard for pure GA)
24. **T-maze navigation** — sequence of cues → correct final action

## Tier 7 — Open-ended

25. **Copy task (NARX)** — reproduce an input sequence after a delimiter
26. **Double pendulum / custom physics** — hand-rolled simulator, fitness = balance time
