# Benchmarks

Summary of measured results. The full log with configs and notes is
[`../FINDINGS.md`](../FINDINGS.md); the task ladder is defined in
[`../TASKS.md`](../TASKS.md).

PASS = every output within 0.5 of target after training (control: full survival).
"Min pool" = smallest compute/memory pool size that passed.

## Tier 1 — single boolean functions

| Task | Min pool | Notes |
|---|---|---|
| xor / xnor / and / or / nand | **4** | xnor needs the bias neuron ([0,0]→1) |
| parity3 | open | 7/8 at pool 10–12, pop 1000–2000; pure search difficulty with tanh readout |

## Tier 2 — multi-bit combinational

| Task | Best result |
|---|---|
| halfadder | **PASS** pool 8–12 |
| fulladder | 7/8 at pool 8–16 (ep 2500 / pop 1000) |
| mul2bit | 13/16 (pool 20, ep 3000, pop 1000) |
| comparator | 12/16 |
| parity4 | 15/16 (pool 16, ep 4000, pop 1500) |

Pattern: more samples/outputs need much more compute; near-misses trend toward PASS
with more compute (same as parity3). Keep `runs=10` for combinational tasks.

## Tier 3 — memory / temporal (`seq:`)

| Task | Result |
|---|---|
| delay2 / detect101 / patterngen | **PASS 3/3** (pool 10, ep 2000–2500, pop 500) |
| tflipflop | PASS 2/4 seeds |
| countmod4 | best 11/12 at pool 12–16, ep 4000, pop 1000 — open |

## Tier 4 — sequential machines

| Task | Result |
|---|---|
| updown | **PASS** pool 12–16 (2/3 seeds) |
| srlatch | **PASS** pool 12–16 (2/3 seeds) |

## Tier 7 — control / open-ended

| Task | Result |
|---|---|
| `control:cartpole` | **PASS 500/500 at pool 4, both seeds** — solved at minimal size |
| `control:doublependulum` | **PASS 1000/1000 on 2/5 seeds** (pool 16–20, ep 2000–4000, pop 1000–2000); other seeds 234–610/1000 |
| `seq:copy` (NARX) | **PASS 5/5 at pool 16–20, ep 5000–6000, pop 1500–2000** |

## Performance notes

- Fitness evaluation and offspring generation are parallelized across the population.
  On 24 cores: parity3 pool=12, 1000 epochs in ~8.5s (was minutes).
- Early stopping on solved tasks (see genetic-algorithm.md).
