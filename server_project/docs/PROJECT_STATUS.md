# Project phase status

Last updated: 2026-07-31

| Phase | Status | Decision |
|---|---|---|
| 0--8.5 | complete | Audits, canonical data, ADVIO models, uncertainty, and zero-shot diagnostics accepted. |
| 9A | complete / Stop | The preregistered sparse-anchor adaptation gate failed. |
| 9B | cancelled | No target-domain neural adapter will be trained. |
| 9C | cancelled | No ADVIO+PerfLoc joint training will be run. |
| 10A | authorized | ADVIO-only one-dimensional height-factor fusion validation. |

Cancellation reason: **Phase 9A preregistered adaptation gate failed**. K=1,
3, and 5 main adaptations did not beat matched fixed physics; K=3 improved
only one of four held-out collection runs; shared-run, cross-device, and
cross-scenario transfer had no stable gain; and the absence of ill-conditioned
fits showed that adding capacity lacked an experimental motivation.

Binding machine-readable decision labels:

- `Phase 9B = cancelled`
- `Phase 9C = cancelled`
- `cancellation reason = Phase 9A preregistered adaptation gate failed`

Phase 10A uses the frozen ADVIO sequence split. Its main table excludes
`advio-23`, which remains a tracking-failure stress test. PerfLoc is not used
for continuous localization or training in this phase.
