# Phase 9A Report: PerfLoc Sparse-Anchor Safe Few-Shot Adaptation

## Verdict

**Stop.** Only Phase 9A was executed. Phase 9B, Phase 9C, and Phase 10 were not started. Under the frozen protocol, no K=1/3/5 target-adapted method improved macro MAE over its matched fixed-physics query set, so the current evidence does **not** justify Phase 9B.

The frozen protocol uses complete nonzero anchor intervals at K=0/1/3/5. The primary support is a chronological nested prefix; five fixed-seed draws are sensitivity analyses and are never searched for a best draw. Primary queries are non-overlapping intervals, with adjacent intervals auxiliary. Query identities, anchor pairs, and any time overlap with support are removed. OnePlus remains excluded from barometer evaluation.

## Frozen source model and safety contract

- Source mean: five-fold ADVIO-only **bounded residual-rate** ensemble.
- Direct residual and dynamic-scale models are not cross-domain main methods.
- Fixed physics is the safety floor. OOD and source-fold disagreement are the source-frozen gates; adapted methods use disagreement because the source OOD gate is a near-hard fallback on PerfLoc. Uncertainty-only gating is not used as a main method.
- Event rate is bounded by `q_max=0.198616 m/s` (maximum source-fold bound).
- Interval correction is bounded by `0.25 m + 0.5 * |physical height|`; all clipping and fallback decisions are recorded.
- Ridge selection for each target outer run uses only the other three PerfLoc collection runs. The target run never enters regularization selection.

## Main result

The least harmful K=3/5 target adaptation was **target_scale_only, K=3**: macro MAE 0.2611 m versus fixed physics 0.2607 m (**+0.156%**). It improved only **1/4** held-out collection runs, far below the required 3/4. Catastrophic-error rate was 0.00%, interval negative-transfer rate 0.14%, explicit fallback rate 0.00%, and clipping rate 0.00%.

- K=1 best target method: **target_scale_only**, 0.2500 m versus 0.2498 m (+0.062%). One shot is not sufficient.
- K=3 best target method: **target_scale_only**, 0.2611 m (+0.156%).
- K=5 best target method: **target_scale_only**, 0.2611 m (+0.157%). Five shots do not improve on three.
- K=0 source bounded residual-rate is safe and close to physics: 0.2824 m versus 0.2841 m (-0.592%). The disagreement-gated K=0 result changes MAE by -0.026%.

## Required diagnostic answers

1. **Is 1-shot enough? No.** Its best target calibration is +0.062% relative to fixed physics.
2. **What do 3-shot and 5-shot improve?** They do not: the least harmful changes are +0.156% and +0.157%, respectively.
3. **Which physical calibration is most stable?** Scale-only. It is one-dimensional, has condition number 1 by construction, requires no correction clipping in the K=3 main result, and is less harmful than drift-only or scale+drift. Stability is not efficacy: its macro MAE still worsens.
4. **Does bounded residual-rate adaptation beat physical calibration? No.** At K=3, rate-affine changes MAE by +0.301%, while scale-only changes it by +0.156%.
5. **Do AS4 and AS5 require different parameters?** The response is scenario-dependent: AS4's best K=3 target method is target_scale_only at 0.2636 m versus 0.2633 m; AS5's is target_rate_affine at 0.2579 m versus 0.2582 m. This asymmetry suggests scenario-specific behavior, but AS5 is too small to support a separate deployable calibration.
6. **Can parameters be shared across devices? Not beneficial.** For K=3 scale-only, per-device changes MAE by +0.156%, shared-run by +0.347%, cross-device by +0.241%, and cross-scenario by +0.716% against scope-matched physics.
7. **How often does the safety system fall back?** The selected adapted method has explicit hard fallback 0.00%, gate activation 100.00%, mean gate 0.270, and near-zero gate 26.83%. The independent OOD baseline is effectively a near-hard fallback on PerfLoc; the adapted main therefore uses the qualified disagreement gate.
8. **Is any improvement just fixed-physics fallback?** There is no macro improvement to claim. The selected adapted gate is nonzero (mean 0.270) and produces real corrections, but those corrections slightly worsen MAE. The OOD-gated zero-shot result matches physics specifically because its gate is near zero.
9. **Which fits are ill-conditioned?** None crossed the frozen `1e8` cutoff: 0/1820 fits were flagged. The maximum recorded condition number was 3.89e+04. Joint models remain less stable and more support-sensitive even without formal cutoff violations.
10. **Is Phase 9B worthwhile now? No.** A frozen-backbone adapter would add capacity where even the pre-registered low-dimensional support fits have no macro benefit. A redesign needs new evidence or a revised calibration pool/protocol before Phase 9B is authorized.
11. **Final conclusion: Stop.** The safety mechanism works—catastrophic error remains zero—but the adaptation value criterion fails.

## Support sensitivity and variance policy

For the selected K=3 method, the five fixed random draws plus chronological main produce relative MAE changes from +0.058% to +0.156% (standard deviation 0.041 percentage points). No best draw was selected. K=5 uses the complete five-interval candidate pool, so all draw prefixes coincide as sets.

Fixed variance remains the main fallback; source-fold disagreement is diagnostic and supplies the qualified safety gate. No horizon-specific few-shot variance, factor-graph-ready variance, or uncertainty-only main gate is claimed.

The Go criterion requires improvement in at least 3/4 runs, a macro gain, near-zero catastrophic failures, no single-device/draw dependence, and a nondegenerate gate. Only the safety condition is met.

## Scope and limitations

Results are reported per device/run/scenario/draw in `phase9a_few_shot.csv`. AS5 has only six non-overlapping query intervals per device before support-overlap exclusion and remains a small-sample result. The five random draws quantify support sensitivity but never determine the selected method. All-pairs intervals are support-only and never counted as primary test units. No target labels were read before the target-blind prediction audit was sealed. Original/raw roots were never opened by the Phase 9A runner, and processed data were read-only.
