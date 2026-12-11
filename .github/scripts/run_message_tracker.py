"""CPU-only, CI-only ROLL #545 regression entry point.

Loads both production files unchanged. Only import-time annotation types, an
unused multimodal collator, logging plumbing and SGLang's message schema are
isolated. This is not a SGLang schema/inference or real-model tokenizer test.
"""

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Literal
import xml.etree.ElementTree as ET

os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
import pytest
from pydantic import BaseModel, ConfigDict


class TextMessageSchema(BaseModel):
    """Minimal valid-text schema boundary, not a replacement for tracker logic."""

    model_config = ConfigDict(extra="allow")
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict] | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class AnnotationOnly:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Unexpected runtime use of isolated annotation-only dependency")


def package(name, path=None):
    module = types.ModuleType(name)
    module.__path__ = [] if path is None else [str(path)]
    sys.modules[name] = module
    return module


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_isolation(repo, test_file):
    # Bypass package initializers only; both relevant source modules execute whole.
    for name in ["roll", "roll.pipeline", "roll.pipeline.agentic", "roll.pipeline.agentic.env_manager", "roll.datasets", "roll.utils"]:
        package(name, repo.joinpath(*name.split(".")))
    transformers = package("transformers")
    transformers.PreTrainedTokenizer = AnnotationOnly
    collator = package("roll.datasets.collator")
    collator.DataCollatorWithPaddingForMM = AnnotationOnly
    log_module = package("roll.utils.logging")
    log_module.get_logger = lambda: logging.getLogger("isolated-roll-validation")
    for name in ["sglang", "sglang.srt", "sglang.srt.entrypoints", "sglang.srt.entrypoints.openai"]:
        package(name)
    protocol = package("sglang.srt.entrypoints.openai.protocol")
    protocol.ChatCompletionMessageParam = TextMessageSchema
    source = repo / "roll/pipeline/agentic/env_manager"
    load_file("roll.pipeline.agentic.env_manager.token_mask_utils", source / "token_mask_utils.py")
    tracker = load_file("roll.pipeline.agentic.env_manager.message_tracker", source / "message_tracker.py")
    original = load_file("roll_message_tracker_reference", test_file)
    assert original.MessageTracker is tracker.MessageTracker
    return tracker, original


def fixture_objects():
    original = sys.modules["roll_message_tracker_reference"]
    tokenizer = original.FakeQwenToolTokenizer()
    tracker = original.MessageTracker(tokenizer)
    return original, tokenizer, tracker


def initial_messages():
    return [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]


def tool_round(original, tokenizer, tracker, history, count, prefix):
    calls = [{"id": f"{prefix}_{i}", "type": "function", "function": {"name": f"read_{i}", "arguments": "{}"}} for i in range(count)]
    assistant = {"role": "assistant", "content": "CALL", "tool_calls": calls}
    original.record_rendered_response(tracker, tokenizer, history, assistant)
    updated = history + [assistant] + [
        {"role": "tool", "tool_call_id": call["id"], "content": f"{prefix}_CONTENTS_{i}"}
        for i, call in enumerate(calls)
    ]
    ids = tracker.process_messages(updated)
    assert ids == tokenizer.apply_chat_template(updated, add_generation_prompt=True)
    # Reusing an unchanged history must not duplicate tokens or tool responses.
    assert tracker.process_messages(updated) == ids
    return updated, ids


def finish_and_check(original, tokenizer, tracker, history, sampled_prompt):
    final = {"role": "assistant", "content": "DONE"}
    original.record_rendered_response(tracker, tokenizer, history, final)
    (trajectory,) = tracker.get_trajectory_data(mode="traj")
    assert tokenizer.decode(trajectory["token_ids"]) == tokenizer.apply_chat_template(history + [final], tokenize=False)[:-1]
    steps = tracker.get_trajectory_data(mode="step")
    # The final training prompt must equal the prompt used to sample its response.
    assert steps[-1]["token_ids"][:len(sampled_prompt)] == sampled_prompt
    assert steps[-1]["response_masks"][:len(sampled_prompt)] == [0] * len(sampled_prompt)
    assert all(v == 1 for v in steps[-1]["response_masks"][len(sampled_prompt):])
    for sample in [trajectory, *steps]:
        assert len(sample["token_ids"]) == len(sample["response_masks"]) == len(sample["logprobs"])
        assert set(sample["response_masks"]) <= {0, 1}


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_tool_run_round_trip(count):
    original, tokenizer, tracker = fixture_objects()
    history = initial_messages()
    tracker.process_messages(history)
    history, ids = tool_round(original, tokenizer, tracker, history, count, "first")
    finish_and_check(original, tokenizer, tracker, history, ids)


def test_two_complete_tool_rounds():
    original, tokenizer, tracker = fixture_objects()
    history = initial_messages()
    tracker.process_messages(history)
    history, _ = tool_round(original, tokenizer, tracker, history, 2, "first")
    history, ids = tool_round(original, tokenizer, tracker, history, 3, "second")
    finish_and_check(original, tokenizer, tracker, history, ids)


def test_plain_text_round_trip():
    original, tokenizer, tracker = fixture_objects()
    history = initial_messages()
    tracker.process_messages(history)
    answer = {"role": "assistant", "content": "FIRST"}
    original.record_rendered_response(tracker, tokenizer, history, answer)
    history = history + [answer, {"role": "user", "content": "FOLLOW UP"}]
    ids = tracker.process_messages(history)
    assert ids == tokenizer.apply_chat_template(history, add_generation_prompt=True)
    finish_and_check(original, tokenizer, tracker, history, ids)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True, help="Unchanged original PR test file, including for baseline runs")
    parser.add_argument("--output", type=Path, default=Path("message-tracker-evidence"))
    parser.add_argument("--junit", type=Path)
    parser.add_argument("--expected-head")
    parser.add_argument("--supplemental", action="store_true", help="Optional extra behavioral checks; default is the unchanged original regression only")
    expected = parser.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expect-pass", action="store_true")
    expected.add_argument("--expect-fail", action="store_true")
    args = parser.parse_args()
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("This validation must run remotely in GitHub Actions")
    repo, test_file, out = args.repo.resolve(), args.tests.resolve(), args.output.resolve()
    if args.junit:
        out = args.junit.resolve().with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    source = repo / "roll/pipeline/agentic/env_manager/message_tracker.py"
    helper = repo / "roll/pipeline/agentic/env_manager/token_mask_utils.py"
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if args.expected_head and head != args.expected_head:
        raise AssertionError(f"Unexpected checkout {head}; expected {args.expected_head}")
    metadata = {
        "head": head,
        "source_sha256": sha256(source),
        "helper_sha256": sha256(helper),
        "original_test_sha256": sha256(test_file),
        "scope": "Unchanged production MessageTracker and token_mask_utils; original PR fake Qwen-style tokenizer; minimal text Pydantic schema substituted for SGLang model; annotation-only and unused multimodal imports isolated. Not full SGLang or real-model integration.",
        "expected": "regression failure" if args.expect_fail else "all pass",
        "supplemental": args.supplemental,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    install_isolation(repo, test_file)
    config = out / "pytest-isolated.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    junit = args.junit.resolve() if args.junit else out / "junit.xml"
    junit.parent.mkdir(parents=True, exist_ok=True)
    targets = [str(test_file)]
    if args.supplemental:
        targets.append(str(Path(__file__).resolve()))
    result = pytest.main([*targets, "--noconftest", "--import-mode=importlib", "-c", str(config), "-q", "--tb=short", f"--junitxml={junit}"])
    if not junit.exists():
        raise RuntimeError("No JUnit produced; cannot claim regression reproduced")
    cases = list(ET.parse(junit).getroot().iter("testcase"))
    failures = [case for case in cases if case.find("failure") is not None]
    errors = [case for case in cases if case.find("error") is not None]
    skipped = [case for case in cases if case.find("skipped") is not None]
    original_failures = [case for case in failures if case.attrib.get("name") == "test_consecutive_tool_responses_share_one_turn"]
    control_names = {"test_plain_text_round_trip", "test_tool_run_round_trip[1]"}
    controls = [case for case in cases if case.attrib.get("name") in control_names]
    controls_pass = len(controls) == 2 and all(case.find("failure") is None and case.find("error") is None and case.find("skipped") is None for case in controls)
    expected_count = 7 if args.supplemental else 1
    if args.expect_fail:
        correct = result == pytest.ExitCode.TESTS_FAILED and len(cases) == expected_count and not errors and not skipped and len(original_failures) == 1 and (controls_pass or not args.supplemental)
        if original_failures:
            correct = correct and "AssertionError" in (original_failures[0].find("failure").text or "")
    else:
        correct = result == pytest.ExitCode.OK and len(cases) == expected_count and not failures and not errors and not skipped
    summary = {**metadata, "pytest_exit_code": int(result), "tests": len(cases), "failures": len(failures), "errors": len(errors), "skipped": len(skipped), "controls_pass": controls_pass, "expectation_satisfied": correct}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
