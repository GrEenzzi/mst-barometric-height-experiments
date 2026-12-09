# Phase 12C Claim Attribution Audit

## Decision

Category **C**. The reduction cannot be attributed primarily to time scaling; factorial ablation indicates that output bounding explains most of the observed improvement.

## 1. Claims attributable to time scaling

Time scaling is supported without bounding=False
and with bounding=False. The marginal effect is
-0.1165 m [-0.1706, -0.0600].
Only effects stable in both controlled comparisons may be called a general
time-scaling contribution.

## 2. Claims attributable to bounding

Bounding is supported in the direct branch=True
and rate branch=True. The marginal effect is
-0.2699 m [-0.3180, -0.2225].

## 3. Claims attributable only to the combined design

The historical Direct-Unbounded versus Rate-Bounded contrast changes both factors.
It is described as a combined-design result unless the corresponding single-factor
contrasts above support a narrower attribution. Interaction is
-0.0710 m [-0.1039, -0.0359].

## 4. Does rate_bounded_static improve final fusion?

Versus VIO-only: paired difference -0.2800 m
[-0.5817, -0.0492],
13/22 sequences improved.

## 5. Does rate_bounded_static exceed fixed physics?

Paired difference 0.1005 m
[-0.0723, 0.2939],
10/22 sequences improved. A negative difference
favors residual-rate; the manuscript must state the observed direction without
using `outperforms` unless the interval supports it.

## 6. Downgraded legacy claims

The old comparison between Direct-Unbounded and Rate-Bounded was confounded by
time scaling, bounding, and unequal training. Any statement assigning the entire
reduction to a unit change or time integration alone is removed and replaced by
the controlled category-C attribution above.

## 7. q_max reproducibility

Complete. All 30 historical formal checkpoints contain exact metadata, all values
reconstruct from train-only source rows, and CUDA replay reproduces every archived
validation prediction with maximum absolute difference
0.
