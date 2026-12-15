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
| 2 | Leduc Hold'em; CFR+, Linear CFR, DCFR, external-sampling MCCFR | Planned |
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
python src/kuhn_cfr.py    # trains 100,000 CFR iterations (~15 s), prints results, saves the plot
pytest                    # runs the sanity tests
```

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
src/kuhn_cfr.py      game, CFR, best response, exploitability, slope fit
tests/test_kuhn.py   sanity tests
results/             generated plots
docs/                monograph corrections and references.bib
```

## References

- Zinkevich et al., *Regret Minimization in Games with Incomplete Information*, NIPS 2007.
- Kuhn, *A Simplified Two-Person Poker*, 1950.
- Brown et al., *Deep Counterfactual Regret Minimization*, ICML 2019.
