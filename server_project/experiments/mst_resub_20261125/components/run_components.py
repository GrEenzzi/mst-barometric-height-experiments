#!/usr/bin/env python3
"""Matched PPN-Affine component training and held-out evaluation for MST."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

VARIANTS = ("scale_only", "drift_only")
FROZEN_SHA256 = "2d1c9734b88f9a25cfebf0b1db72ec10da978e51036841a4eea351d90d0f177e"
DEFAULT_ARCHIVE = Path("/root/autodl-tmp/baro_height_fusion/experiments/accuracy_upgrade")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as temp:
        json.dump(data, temp, indent=2, sort_keys=True, allow_nan=False)
        temp.flush()
        os.fsync(temp.fileno())
    Path(temp.name).replace(path)


def setup(args):
    import yaml
    args.archive = args.archive.resolve()
    args.output = args.output.resolve()
    if args.output.is_relative_to(args.archive):
        raise ValueError("Use a new output directory outside the locked archive")
    project = args.archive.parents[1]
    sys.path[:0] = [str(args.archive / "scripts"), str(project / "src")]
    frozen_file = args.archive / "frozen_final_config.yaml"
    if file_hash(frozen_file) != FROZEN_SHA256:
        raise RuntimeError("Unexpected frozen protocol")
    frozen = yaml.safe_load(frozen_file.read_text())
    import common
    base = common.load_config()
    if file_hash(args.archive / "configs/base.yaml") != frozen["base_config_sha256"]:
        raise RuntimeError("Base configuration checksum mismatch")
    return base, frozen


def restricted_model(build, variant, spec, **kwargs):
    if spec["family"] != "ppn_affine" or variant not in VARIANTS:
        raise ValueError("Unsupported component contrast")
    # Multiplying one bounded output by zero removes that path and blocks its
    # task gradients throughout training, including both sequence losses.
    ppn = dict(kwargs.pop("ppn_config"))
    ppn["drift_rate_limit_mps" if variant == "scale_only" else "scale_limit"] = 0.
    return build(spec, ppn_config=ppn, **kwargs)


def checkpoint_dir(args):
    return args.output / "checkpoints" / args.variant / f"fold_{args.fold}" / f"seed_{args.seed}"


def train(args, base, frozen):
    import train_window as original
    import models
    import torch
    if args.seed not in frozen["seeds"]:
        raise ValueError("Unknown seed")
    if not (args.archive / "cache/dev" / f"fold_{args.fold}" / "training_normalizer.json").is_file():
        raise FileNotFoundError("The archived inner-training normalizer is required")
    destination = checkpoint_dir(args)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_suffix(".lock")
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        manifest = destination / "component.json"
        if manifest.is_file():
            record = json.loads(manifest.read_text())
            if file_hash(destination / "best_checkpoint.pt") != record["checkpoint_sha256"]:
                raise RuntimeError("Completed component checkpoint has changed")
            return
        if destination.exists():
            raise RuntimeError(f"Unrecognized incomplete checkpoint directory {destination}")
        # Stage and publish a complete seed directory atomically; the original
        # trainer writes only its checkpoints here and reads archived dev data.
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            sandbox = Path(scratch)
            (sandbox / "cache").symlink_to(args.archive / "cache", target_is_directory=True)
            original.EXPERIMENT_ROOT = sandbox
            original.build_model = lambda spec, **kw: restricted_model(models.build_model, args.variant, spec, **kw)
            original.parse_args = lambda: argparse.Namespace(stage="focused_full", model="ppn_affine",
                fold=args.fold, seed=args.seed, loss_set="L0", loss_weights_json=None, epochs=int(frozen["training_epochs"]),
                patience=int(frozen["early_stopping_patience"]), force_linear_head=False, no_imu=False,
                native_only=False, low_memory=True, train_groups_json=None, prediction_groups_json=None,
                run_tag=None, force=False, device=args.device)
            if original.main() != 0:
                raise RuntimeError("Archived trainer returned an error")
            source = sandbox / "checkpoints/focused_full/ppn_affine" / f"advio_outer_{args.fold}" / f"seed_{args.seed}/L0"
            checkpoint = source / "best_checkpoint.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            provenance = payload["provenance"]
            if provenance["outer_test_sequences_loaded"] or provenance["perfloc_loaded"]:
                raise RuntimeError("Development role guard failed")
            fold = original.load_folds(base)[args.fold]
            if set(provenance["inner_training_sequences"]) != set(fold["train_groups"]) or set(provenance["inner_validation_sequences"]) != set(fold["validation_groups"]):
                raise RuntimeError("Development groups differ from the locked fold")
            # The restricted output bounds are not tensors in state_dict; save
            # the restriction and embed remapping info for portable inference.
            provenance["mst_component"] = args.variant
            provenance["normalizer_path"] = str(args.archive / "cache/dev" / f"fold_{args.fold}" / "training_normalizer.json")
            torch.save(payload, checkpoint)
            sha = file_hash(checkpoint)
            summary_file = source / "run_summary.json"
            summary = json.loads(summary_file.read_text())
            summary.update(mst_component=args.variant, normalizer_path=provenance["normalizer_path"], checkpoint_sha256=sha)
            atomic_json(summary_file, summary)
            atomic_json(source / "component.json", {"variant":args.variant, "fold":args.fold, "seed":args.seed,
                "checkpoint_sha256":sha, "frozen_protocol_sha256":FROZEN_SHA256,
                "archive_trainer_sha256":file_hash(args.archive / "scripts/train_window.py"),
                "training_epochs_max":frozen["training_epochs"], "patience":frozen["early_stopping_patience"],
                "best_epoch":int(payload["best_epoch"]), "normalizer_state_hash":provenance["normalizer_state_hash"]})
            source.rename(destination)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "replay", "evaluate", "summarize"))
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--processed-root", type=Path)
    p.add_argument("--skip-fusion",action="store_true", help="replay only: skips graph replay on hosts without the original processed trajectories")
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--seed", type=int, choices=(260730,20260731,314159))
    p.add_argument("--variant", choices=VARIANTS)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.skip_fusion and args.command != "replay":
        p.error("--skip-fusion is supported only by replay")
    if args.command == "train" and (args.fold is None or args.seed is None or not args.variant):
        p.error("train requires --fold --seed --variant")
    if args.command == "evaluate" and args.fold is None:
        p.error("evaluate requires --fold")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    base, frozen = setup(args)
    if args.command == "train":
        train(args, base, frozen)
    else:
        import component_evaluation
        if args.command == "replay":
            component_evaluation.replay(args, base, frozen)
        elif args.command == "evaluate":
            component_evaluation.evaluate_fold(args, base, frozen)
        else:
            component_evaluation.summarize(args, base, frozen)


if __name__ == "__main__":
    main()
