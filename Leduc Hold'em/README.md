# BluffNet

Learning poker equilibria with Counterfactual Regret Minimization (CFR) and Deep CFR.

Poker is an imperfect-information game: optimal play needs *randomised* strategies
(bluffing at exactly the right frequency). This project computes such strategies by
self-play and measures how close they are to a Nash equilibrium using exact
**exploitability**.

## Roadmap

| Week | Goal | Status |
|------|------|--------|
| 1 | Kuhn Poker, vanilla CFR, exact best response / exploitability | Done |
| 2 | Leduc Hold'em; CFR+, Linear CFR, DCFR, external-sampling MCCFR | Done |
| 3 | Deep CFR (advantage + strategy networks, reservoir buffers) | Planned |
| 4 | Duplicate-deal evaluation, report | Planned |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/kuhn_cfr.py                      # Week 1: Kuhn CFR, plot -> results/
pytest                                      # all tests (OpenSpiel cross-check runs if installed)

# Week 2: one run per algorithm, then plot + summary table
python src/run_week2.py run cfr_plus 20000
python src/run_week2.py run mccfr 500000 0  # last argument = seed
python src/run_week2.py plot
```
Algorithm names: `cfr_sim cfr_alt cfr_plus lcfr dcfr mccfr mccfr_linear`.
`pip install open_spiel` is optional and only used by the cross-validation test.

## Week 1 results (Kuhn Poker, 100,000 iterations)

| Check | Result | Theory |
|-------|--------|--------|
| Game value for Player 1 | -0.05555 | -1/18 = -0.05556 |
| Exploitability (average strategy) | 6.3e-4 chips/hand | 0 at equilibrium (target < 0.005) |
| Log-log slope, average strategy (T >= 100) | -0.52 | <= -0.5 worst-case bound (Zinkevich et al.) |
| Log-log slope, last iterate | 0.02 | no convergence guarantee |
| King bet vs 3 x Jack bluff | 0.663 vs 0.660 | bK = 3 bJ |
| Queen call after check-bet | 0.555 vs 0.553 | alpha + 1/3 |
| Player 2 Jack bluff / Queen call | 0.332 / 0.336 | 1/3 each |

The 1:3 bluff-to-value ratio and the game value emerge from self-play without being
hard-coded. The exact bluff frequency alpha is not unique (Kuhn has a one-parameter
family of equilibria for Player 1, alpha in [0, 1/3]); the ratios and the value are.

![CFR convergence on Kuhn Poker](results/kuhn_cfr_convergence.png)

The *average* strategy converges at roughly the theoretical T^(-1/2) rate, while the
*last iterate* keeps oscillating at about 0.2 chips/hand. This is why CFR returns the
reach-weighted average strategy, not the final one.

## Week 2 results (Leduc Hold'em)

Leduc: 6 cards, ante 1, bet sizes 2 / 4, at most 2 raises per round, 288 information
sets (suits abstracted). Every solver runs on the same game interface; the tabular
solvers run on a compiled game tree so a full CFR iteration takes well under a millisecond.

| Algorithm | Final exploitability | Iterations | Nodes to reach 1e-2 | Nodes to reach 1e-3 |
|---|---|---|---|---|
| CFR (simultaneous) | 6.8e-03 | 20,000 | 1.1e+08 | not reached |
| CFR (alternating) | 1.2e-03 | 20,000 | 2.4e+07 | not reached |
| CFR+ | 2.5e-06 | 20,000 | 2.6e+06 | 8.9e+06 |
| Linear CFR | 6.8e-04 | 20,000 | 7.0e+06 | 2.3e+08 |
| DCFR (1.5, 0, 2) | 3.0e-06 | 20,000 | 2.0e+06 | 6.4e+06 |
| ES-MCCFR (3 seeds) | 1.9e-02 | 500,000 | not reached | not reached |
| ES-MCCFR, linear weights (3 seeds) | 1.8e-02 | 500,000 | not reached | not reached |

All converged strategies give Player 1 a game value of about -0.0856 chips/hand.
"Nodes touched" counts every game-tree node visited (an alternating iteration is two
traversals), so it is a fair measure of computation across full-traversal and sampling methods.

![Leduc convergence](results/week2_leduc_convergence.png)

**Findings**
- DCFR and CFR+ are roughly 3-4 orders of magnitude less exploitable than vanilla CFR after
  the same number of iterations; Linear CFR helps only modestly here.
- Alternating updates alone make vanilla CFR about 6x less exploitable at 20,000 iterations.
- On a game this small, full-traversal CFR+/DCFR beat external-sampling MCCFR by node count.
  Sampling pays off only when the tree is too large to traverse (full Hold'em), which is why
  Deep CFR (Week 3) is built on external-sampling traversals.

**Validation**
- The Leduc implementation matches OpenSpiel: uniform-policy exploitability is identical
  (2.3736111...) and alternating vanilla CFR matches OpenSpiel's `CFRSolver` to 1e-9
  (`tests/test_week2.py`).
- Hand-computed payoffs for fold, showdown, pair-vs-high-card, and raise-cap cases.
- On Kuhn, the tree solver reproduces the Week 1 solver exactly once Week 1's strategies
  are frozen per iteration (Week 1 refreshes them after every deal, a slightly different
  but equally valid ordering).
- Note: CFR+ here is not bit-identical to OpenSpiel's (5.07e-3 vs 4.96e-3 at 200 iterations)
  because of small differences in how the linear average is accumulated.

## How it works

- **Information set** = own card + public betting history (e.g. `Qpb`).
- **CFR** accumulates counterfactual regret per information set, plays by regret
  matching, and returns the reach-weighted *average* strategy.
- **Exploitability** is computed exactly: a best response is found by grouping deals
  by the best-responder's own card (its information set), and
  `eps = 1/2 [u1(BR1, s2) + u2(s1, BR2)]`.
- The evaluator is validated against the analytic equilibrium family before CFR is trusted.

## Layout

```
src/kuhn_cfr.py      Week 1: standalone Kuhn CFR, best response, exploitability
src/games.py         Kuhn and Leduc behind one OpenSpiel-like interface
src/tree.py          compiles a game to flat arrays; policy evaluation, exact best response
src/cfr.py           CFR, CFR+, Linear CFR, DCFR on the compiled tree
src/mccfr.py         external-sampling MCCFR on the state interface
src/run_week2.py     experiments, plot, summary table
tests/               Week 1 and Week 2 tests
results/             plots; results/week2/*.json holds the raw runs
docs/                monograph corrections and references.bib
```

## References

- Zinkevich et al., *Regret Minimization in Games with Incomplete Information*, NIPS 2007.
- Kuhn, *A Simplified Two-Person Poker*, 1950.
- Brown et al., *Deep Counterfactual Regret Minimization*, ICML 2019.
