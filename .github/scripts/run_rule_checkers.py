"""Remote-only, isolated execution of ROLL PR #546's unchanged ten pytest cases.

This loads the complete real production module, not extracted/copied functions.
Only the unused distributed-worker import boundary is replaced. Real nltk,
langdetect, codetiming, tqdm and pytest packages are required. It is not a
distributed worker or training integration test.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import types


TEST_BLOB = "a3b19302c43b3d2111174fae424c1685be48eb53"
MODULE_NAME = "roll.pipeline.rlvr.rewards.ifeval_rule_reward_worker"
SOURCE_PATH = Path("roll/pipeline/rlvr/rewards/ifeval_rule_reward_worker.py")
TESTED_FUNCTIONS = (
    "validate_choice",
    "validate_frequency_capital_words",
    "validate_json_format",
    "validate_response_language",
    "verify_keyword_frequency",
    "verify_sentence_constraint",
)


def unavailable(*args, **kwargs):
    raise AssertionError("The isolated rule-checker test must not call worker infrastructure")


class UnavailableWorker:
    def __init__(self, *args, **kwargs):
        unavailable()


def register(**kwargs):
    # Used only while defining unused worker methods; no worker is instantiated.
    def identity(function):
        return function

    return identity


def make_module(name, *, package_path=None, **attributes):
    module = types.ModuleType(name)
    module.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=package_path is not None)
    if package_path is not None:
        module.__path__ = [str(package_path)]
    module.__dict__.update(attributes)
    sys.modules[name] = module
    parent_name, _, child_name = name.rpartition(".")
    if parent_name in sys.modules:
        setattr(sys.modules[parent_name], child_name, module)
    return module


def load_real_module(repo):
    # Package shells avoid rewards/__init__.py importing unrelated GPU workers.
    # Their __path__ still points to the actual checkout. No checker is stubbed.
    packages = (
        "roll", "roll.pipeline", "roll.pipeline.rlvr", "roll.pipeline.rlvr.rewards",
        "roll.configs", "roll.distributed", "roll.distributed.executor",
        "roll.distributed.scheduler", "roll.models", "roll.utils",
    )
    for name in packages:
        make_module(name, package_path=repo.joinpath(*name.split(".")))
    # The selected source imports these modules, but its tested pure functions
    # do not use them. Missing attributes fail instead of returning mock values.
    make_module("ray")
    make_module("torch")
    make_module("roll.configs.worker_config", WorkerConfig=UnavailableWorker)
    make_module("roll.distributed.executor.worker", Worker=UnavailableWorker)
    make_module(
        "roll.distributed.scheduler.decorator",
        Dispatch=types.SimpleNamespace(ONE_TO_ALL="ONE_TO_ALL", DP_MP_COMPUTE="DP_MP_COMPUTE"),
        register=register,
    )
    make_module("roll.distributed.scheduler.protocol", DataProto=UnavailableWorker)
    make_module(
        "roll.models.model_providers",
        default_reward_model_provider=unavailable,
        default_tokenizer_provider=unavailable,
    )
    make_module("roll.utils.logging", get_logger=lambda: logging.getLogger("roll-rule-checker-audit"))
    source = repo / SOURCE_PATH
    spec = importlib.util.spec_from_file_location(MODULE_NAME, source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    for name in TESTED_FUNCTIONS:
        function = getattr(module, name)
        if function.__module__ != MODULE_NAME or Path(function.__code__.co_filename).resolve() != source:
            raise AssertionError(f"{name} was not loaded directly from the selected source")
    return source


class Audit:
    def __init__(self):
        self.nodeids = []
        self.passed = []
        self.failed = []
        self.skipped = []
        self.infrastructure_errors = []

    def pytest_collection_finish(self, session):
        self.nodeids = [item.nodeid for item in session.items]

    def pytest_collectreport(self, report):
        if report.failed:
            self.infrastructure_errors.append(str(report.longrepr))

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.append(report.nodeid)
        elif report.failed and report.when != "call":
            self.infrastructure_errors.append(f"{report.nodeid}: {report.when}: {report.longrepr}")
        elif report.when == "call":
            (self.failed if report.failed else self.passed).append(report.nodeid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--tests", required=True, type=Path)
    parser.add_argument("--junit", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--expected-head")
    expectations = parser.add_mutually_exclusive_group(required=True)
    expectations.add_argument("--expect-pass", action="store_true")
    expectations.add_argument("--expect-fail", action="store_true")
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("This validation entry point must run remotely in GitHub Actions")
    repo, tests, junit = args.repo.resolve(), args.tests.resolve(), args.junit.resolve()
    summary_file = args.summary.resolve() if args.summary else junit.with_suffix(".summary.json")
    test_bytes = tests.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(test_bytes)).encode() + b"\0" + test_bytes).hexdigest()
    if blob != TEST_BLOB:
        raise AssertionError(f"Expected the unchanged original test blob {TEST_BLOB}; got {blob}")
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if args.expected_head and (len(args.expected_head) < 7 or not head.startswith(args.expected_head)):
        raise AssertionError(f"Unexpected checkout: {head}; expected {args.expected_head}")
    # Import real language dependencies before injecting any framework shells.
    import nltk
    import langdetect
    import codetiming
    import tqdm
    import pytest

    versions = {name: importlib.metadata.version(name) for name in ("pytest", "nltk", "langdetect", "codetiming", "tqdm")}
    for module in (nltk, langdetect):
        if not getattr(module, "__file__", None):
            raise AssertionError("Language libraries must be real installed packages")
    source = load_real_module(repo)
    audit = Audit()
    junit.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.chdir(repo)
    result = int(pytest.main([
        "--noconftest", "-o", "addopts=", "--rootdir", str(tests.parent),
        "-p", "no:cacheprovider", "-ra", "-q", f"--junitxml={junit}", str(tests),
    ], plugins=[audit]))
    valid = len(audit.nodeids) == 10 and not audit.skipped and not audit.infrastructure_errors
    if args.expect_pass:
        valid = valid and result == 0 and len(audit.passed) == 10 and not audit.failed
    else:
        # Eight failures are deterministic in the unchanged regression suite.
        # The language-detection regression may add another failure; do not
        # freeze its nondeterministic baseline outcome to an exact count.
        valid = valid and result == 1 and len(audit.failed) >= 8 and len(audit.failed) + len(audit.passed) == 10
    summary = {
        "repo": str(repo), "head": head, "production_file": str(source),
        "production_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "test_file": str(tests), "test_git_blob": blob,
        "test_sha256": hashlib.sha256(test_bytes).hexdigest(), "versions": versions,
        "python": sys.version, "pytest_exit_code": result,
        "expected": "all_pass" if args.expect_pass else "baseline_regressions",
        "validation_succeeded": valid, "collected": audit.nodeids,
        "passed": audit.passed, "failed": audit.failed, "skipped": audit.skipped,
        "infrastructure_errors": audit.infrastructure_errors,
        "isolation": "Only worker-framework imports are stubbed; full real source and unchanged test file run",
        "scope": "pure IFEval checker regression tests; not Ray/GPU/worker integration",
    }
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"head": head, "pytest_exit_code": result, "collected": len(audit.nodeids),
                      "passed": len(audit.passed), "failed": len(audit.failed), "skipped": len(audit.skipped),
                      "infrastructure_errors": len(audit.infrastructure_errors), "validation_succeeded": valid}))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
