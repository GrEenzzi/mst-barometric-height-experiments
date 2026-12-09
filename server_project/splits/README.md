# Frozen grouped splits

No split is frozen during Phase 0. Final split YAML files will be created only
after the Phase 4 feasibility audit measures the distribution of useful vertical
motion across complete sequences and runs.

The default candidate is an outer sequence-level grouped split with an inner
complete-sequence validation split. Five folds may be replaced by four folds,
leave-one-sequence-out, or deterministic manually balanced grouped folds when
five folds would yield materially empty or imbalanced vertical test sets.
