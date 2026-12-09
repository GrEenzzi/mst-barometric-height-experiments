import json
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
START = "50a8bf4a774a87323d72a6d27601db550188bdd7"


def test_phase11_6_does_not_modify_protected_tracked_sources_or_paper():
    changed = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "diff", "--name-only", START, "--"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    protected = [
        path
        for path in changed
        if "phase11_7" not in path.lower()
        and (
            path.startswith("configs/experiments/phase11")
            or path.startswith("scripts/run_phase11")
            or path.startswith("scripts/build_phase11")
            or path in {"PHASE_11_REPORT.md", "PHASE_11_STATISTICAL_VALIDATION.md"}
            or path.endswith("/main.tex")
            or path == "main.tex"
        )
    ]
    assert protected == []


def test_frozen_canonical_hash_matches_phase11_manifest():
    payload = json.loads(
        (PROJECT_ROOT / "outputs/manifests/phase11_6_protected_integrity.json").read_text()
    )
    assert payload["canonical_identical"]
    assert payload["protected_ok"]
