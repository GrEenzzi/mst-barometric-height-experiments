# Phase 12C Final Report

## Outcome

All historical residual-rate bounds were recovered as exact checkpoint metadata,
the archived validation predictions were reproduced on CUDA with maximum absolute
difference 0,
and the matched 2x2 factorial contains all 120 planned jobs. The attribution
decision is **C**: The reduction cannot be attributed primarily to time scaling; factorial ablation indicates that output bounding explains most of the observed improvement.

Bounded residual-rate/static fusion has three-seed vertical ATE
**0.8767 +/- 0.0592 m**. Its
paired difference versus VIO-only is -0.2800 m
[-0.5817, -0.0492],
and versus fixed physics/static is 0.1005 m
[-0.0723, 0.2939].

## Exact q_max values

- advio_outer_0, native: 0.1943076808156376 m/s (2112 source-training events)
- advio_outer_1, native: 0.17065271698374715 m/s (2096 source-training events)
- advio_outer_2, native: 0.16367432804601592 m/s (2101 source-training events)
- advio_outer_3, native: 0.17813280009586421 m/s (2239 source-training events)
- advio_outer_4, native: 0.19861630110634354 m/s (2189 source-training events)
- advio_outer_0, causal_0p5hz: 0.1943076808156376 m/s (2112 source-training events)
- advio_outer_1, causal_0p5hz: 0.17065271698374715 m/s (2096 source-training events)
- advio_outer_2, causal_0p5hz: 0.16367432804601592 m/s (2101 source-training events)
- advio_outer_3, causal_0p5hz: 0.17813280009586421 m/s (2239 source-training events)
- advio_outer_4, causal_0p5hz: 0.19861630110634354 m/s (2189 source-training events)

Historical 0.5-Hz training reused the matching native-fold value. All three seeds
share the same bound within a fold/rate view. Every Phase 12C bounded checkpoint
stores its output bound in provenance, and inference has no bound default.

## Factorial effects on 16-s mismatch penalty

- Time-scaling marginal effect (rate minus direct; negative is favorable):
  -0.1165 m, 95% CI [-0.1706, -0.0600].
- Bounding marginal effect (bounded minus unbounded; negative is favorable):
  -0.2699 m, 95% CI [-0.3180, -0.2225].
- Interaction: -0.0710 m, 95% CI
  [-0.1039, -0.0359].
- Time scaling without bounding: estimate 0.0810 m, 95% CI [0.0129, 0.1461] m; stable=False.
- Time scaling with bounding: estimate 0.1520 m, 95% CI [0.1036, 0.1991] m; stable=False.
- Bounding for direct outputs: estimate 0.2344 m, 95% CI [0.1775, 0.2935] m; stable=True.
- Bounding for rate outputs: estimate 0.3054 m, 95% CI [0.2637, 0.3474] m; stable=True.

## Answers to the 23 required questions

1. **Were all historical q_max values recovered exactly?** Yes; all 30 formal
   checkpoints are `exact_metadata`.
2. **If not, which experiments were rerun?** Not applicable. No legacy result was
   invalidated or overwritten; only the new controlled factorial was trained.
3. **Final q_max rule:** Native-fold source-training ADVIO events only;
   `Q_0.95(abs(r*)/max(delta_t,0.001))` with NumPy `method="linear"`, clipped to
   [0.01, 0.50] m/s. Historical and Phase 12C 0.5-Hz rate-bounded training reuse
   the matching native-fold bound.
4. **Exact fold/rate q_max values:** Listed above and in `qmax_values.csv/.tex`.
5. **Embedded in checkpoints?** Yes; bounded inference requires `output_bound`
   provenance and has no default.
6. **Identical factorial architecture?** Yes; all 120 rows have the same parameter
   shapes/count within each fold/seed/rate block; only two parameter-free output
   switches change.
7. **Identical training settings?** Yes; every row has the same frozen training
   signature (2 complete sequences, 80 epochs maximum, patience 12, AdamW,
   learning rate 0.001, weight decay 0.0001, Huber 0.1, 1/0.5/0.5 horizon weights,
   and gradient clipping 5).
8. **Time-scaling main effect:** -0.1165 m
   [-0.1706, -0.0600].
9. **Bounding main effect:** -0.2699 m
   [-0.3180, -0.2225].
10. **Interaction:** -0.0710 m
    [-0.1039, -0.0359].
11. **Primary source of mismatch reduction:** The reduction cannot be attributed primarily to time scaling; factorial ablation indicates that output bounding explains most of the observed improvement.
12. **Does Direct-Bounded retain rate mismatch?** True.
    Its native-trained and 0.5-Hz-trained
    mean penalties are 0.1073 m and
    0.6939 m, respectively; both directions
    and all seeds remain in the formal contrast.
13. **Does Rate-Unbounded retain a lower penalty than Direct-Bounded?**
    False. Its native-trained and 0.5-Hz-trained
    mean penalties are 0.6844 m and
    0.4235 m; stable unbounded time-scaling
    support=False.
14. **Residual-rate/static vertical ATE:** 0.8767 +/-
    0.0592 m across three seeds (260730:0.919533201;314159:0.793014127;20260731:0.917680963).
15. **Better than VIO-only?** True; paired difference
    -0.2800 m, with
    13/22 sequences improved.
16. **Better than fixed physics/static?** False; paired difference
    0.1005 m, with
    10/22 sequences improved.
17. **Three-seed stability:** stable; per-seed ATE range is
    0.1265 m.
18. **Which manuscript statements were replaced?** See
    `MANUSCRIPT_REPLACEMENT_AUDIT.csv`.
19. **Was the missing-q_max declaration removed?** True.
20. **Did main.pdf compile?** True.
21. **Undefined citations/references?** citations=0,
    references=0.
22. **Unresolved reproducibility issue?** No q_max or factorial-protocol issue
    remains; the remaining scientific limitations are domain scope and bound
    sensitivity, not missing execution metadata.
23. **Ready for formal submission?** ready for formal submission after author review.

## Integrity

- Frozen experiment base: `a5c584f3eeb825d629d193a1bac16e97427ede20`.
- Factorial jobs: 120/120 complete; test-based selection: none.
- Protected historical inputs/results: 31/31 hashes
  unchanged after Phase 12C.
- Main fusion set: 22 valid ADVIO sequences; advio-23 remains stress-only.
- Static fusion covariance is validation-only for every method and seed.
