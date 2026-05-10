import re
import sys

import yaml

from llm_test.backends import make_backend
from llm_test.config import Config


def cmd_test(cfg: Config, args) -> None:
    with open(args.tests) as f:
        tests = yaml.safe_load(f)

    backend = make_backend(cfg)
    prompt_tests = [t for t in tests if "prompt" in t]
    chat_tests = [t for t in tests if "messages" in t]

    results: dict[str, tuple[dict, str]] = {}
    if prompt_tests:
        outs = backend.generate([t["prompt"] for t in prompt_tests], cfg.sampling)
        for t, o in zip(prompt_tests, outs):
            results[t["name"]] = (t, o)
    if chat_tests:
        outs = backend.chat([t["messages"] for t in chat_tests], cfg.sampling)
        for t, o in zip(chat_tests, outs):
            results[t["name"]] = (t, o)

    passed = failed = 0
    for name, (t, output) in results.items():
        ok, reasons = _check(output, t.get("checks", {}))
        if ok:
            print(f"[PASS] {name}")
            passed += 1
        else:
            print(f"[FAIL] {name}")
            for r in reasons:
                print(f"   - {r}")
            print(f"   output: {output[:200]!r}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed (of {passed + failed})")
    sys.exit(1 if failed else 0)


def _check(output: str, checks: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    lo = output.lower()
    for needle in checks.get("contains", []):
        if needle.lower() not in lo:
            reasons.append(f"missing substring: {needle!r}")
    for needle in checks.get("not_contains", []):
        if needle.lower() in lo:
            reasons.append(f"unexpected substring: {needle!r}")
    if pattern := checks.get("regex"):
        if not re.search(pattern, output):
            reasons.append(f"regex did not match: {pattern!r}")
    if (mn := checks.get("min_length")) and len(output) < mn:
        reasons.append(f"output too short: {len(output)} < {mn}")
    if (mx := checks.get("max_length")) and len(output) > mx:
        reasons.append(f"output too long: {len(output)} > {mx}")
    return (not reasons, reasons)
