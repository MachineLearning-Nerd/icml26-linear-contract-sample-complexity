"""Fail-closed verification for the final linear-contract repository surface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CANONICAL = "MachineLearning-Nerd <MachineLearning-Nerd@users.noreply.github.com>"
EXPECTED_REMOTE = (
    "https://github.com/MachineLearning-Nerd/"
    "icml26-linear-contract-sample-complexity"
)
REQUIRED_FILES = (
    "README.md",
    "STATUS.md",
    "CLAIM_EVIDENCE.md",
    "SOURCE_MANIFEST.md",
    "BRANCH_AUDIT.md",
    "CITATION.cff",
    "docs/SOURCE_AUDIT.md",
    "outputs/claim1_summary.json",
    "outputs/claim2_summary.json",
    "outputs/summary.json",
)


def command(*args: str) -> str:
    completed = subprocess.run(
        args,
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return completed.stdout


def fail(message: str) -> None:
    raise SystemExit(message)


def main() -> None:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).is_file()]
    if missing:
        fail(f"missing required files: {missing}")

    if command("git", "branch", "--show-current").strip() != "main":
        fail("expected current branch main")

    remote = command("git", "remote", "get-url", "origin").strip()
    if remote.rstrip("/").removesuffix(".git") != EXPECTED_REMOTE:
        fail(f"unexpected origin: {remote}")

    refs = command("git", "for-each-ref", "--format=%(refname)").splitlines()
    forbidden = [
        ref
        for ref in refs
        if ref.endswith("/master") or "/orx/" in ref or ref.endswith("/orx")
    ]
    if forbidden:
        fail(f"legacy branches remain: {forbidden}")

    identity_lines = command(
        "git", "log", "--all", "--format=%an <%ae>%x09%cn <%ce>"
    ).splitlines()
    noncanonical = [
        line for line in identity_lines if line.split("\t") != [CANONICAL, CANONICAL]
    ]
    if noncanonical:
        fail(f"non-canonical commit identities: {noncanonical[:3]}")

    claim1 = json.loads((ROOT / "outputs/claim1_summary.json").read_text())
    if not claim1["all_eum_trials_within_epsilon"]:
        fail("expanded EUM suite has a recorded failure")
    if not claim1["all_lower_bound_wrong_region_regrets_exceed_epsilon"]:
        fail("lower-bound wrong-region checks failed")
    if claim1["model_count"] != 4 or claim1["total_eum_configurations"] != 20:
        fail("unexpected EUM configuration count")
    if claim1["total_multinomial_trials"] != 163840:
        fail("unexpected EUM trial count")
    if claim1["largest_failure_rate_upper_confidence"] >= claim1["smallest_tested_delta"]:
        fail("EUM confidence bound is not below the smallest tested delta")

    claim2 = json.loads((ROOT / "outputs/claim2_summary.json").read_text())
    if not claim2["all_trials_within_epsilon"]:
        fail("expanded uniform suite has a recorded failure")
    if not claim2["all_failure_rates_certified_below_delta"]:
        fail("uniform-suite confidence certification failed")
    if claim2["model_count"] != 4 or claim2["total_configurations"] != 20:
        fail("unexpected uniform configuration count")
    if claim2["total_trials"] != 163840:
        fail("unexpected uniform trial count")
    if not claim2["negative_control_n16"]["rejection_power_demonstrated"]:
        fail("uniform negative control did not demonstrate rejection power")

    pytest_output = command(sys.executable, "-m", "pytest", "-q", "repro/tests")
    if "passed" not in pytest_output:
        fail("focused pytest run did not report passing tests")

    print("FINAL_VERIFICATION_PASS")
    print("branch=main")
    print(f"origin={remote}")
    print("commit_identity=canonical")
    print("eum_finite_suite=PASS")
    print("uniform_finite_suite=PASS")
    print("lower_bound_reconstruction=PASS")
    print("negative_controls=PASS")
    print("focused_tests=PASS")


if __name__ == "__main__":
    main()
