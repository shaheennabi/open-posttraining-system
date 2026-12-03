"""Validate or run a JSON ExperimentSpec from the command line."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

from evaluation import (
    EvaluationEngine,
    ExperimentRunner,
    ExperimentSpec,
    default_verifier_registry,
    load_task_suite,
    register_task_verifiers,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path, help="ExperimentSpec JSON file")
    parser.add_argument("--suite", type=Path, default=Path("evaluation/tasks/suite.json"))
    parser.add_argument("--output", type=Path, default=Path("run-data/experiments"))
    parser.add_argument("--validate-only", action="store_true", help="validate without constructing execution dependencies")
    parser.add_argument("--execution-factory", help="Python callable as package.module:function returning TrialExecution")
    args = parser.parse_args(argv)

    try:
        spec = ExperimentSpec.from_dict(json.loads(args.spec.read_text(encoding="utf-8")))
        verifiers = default_verifier_registry()
        suite = load_task_suite(args.suite, verifiers)
        register_task_verifiers(verifiers, suite)
        if args.validate_only:
            runner = ExperimentRunner(suite, EvaluationEngine(verifiers), _unused_factory, args.output)
            runner.validate(spec)
            print(f"Valid experiment {spec.experiment_id}: {len(spec.task_case_ids)} task case(s), "
                  f"{len(spec.conditions)} condition(s), {spec.repetitions} repetition(s).")
            return 0
        if not args.execution_factory:
            parser.error("--execution-factory is required unless --validate-only is set")
        factory = _load_factory(args.execution_factory)
        runner = ExperimentRunner(suite, EvaluationEngine(verifiers), factory, args.output)
        result = runner.run(spec)
        result_data = result.to_dict()
        summaries = result_data["summaries"]
        group_fields = (
            "attempted", "completed", "failed_execution", "passed", "failed_task", "inconclusive",
            "blocked", "errors", "evaluable_denominator", "attempted_denominator",
            "success_rate_evaluable", "success_rate_attempted", "evaluation_status_counts",
        )
        print(json.dumps({"experiment_id": result.experiment_id,
                          "status": result.status,
                          "output_directory": str(args.output / result.experiment_id),
                          "summary": {
                              "planned_trials": summaries["planned_trials"],
                              "attempted_trials": summaries["attempted_trials"],
                              "status_counts": summaries["status_counts"],
                              "groups": {
                                  group_id: {key: group[key] for key in group_fields}
                                  for group_id, group in summaries["groups"].items()
                              },
                          }}, indent=2))
        return 0 if result.status == "completed" else 1
    except (OSError, ValueError, TypeError, json.JSONDecodeError, ImportError, AttributeError) as exc:
        print(f"experiment error: {exc}", file=sys.stderr)
        return 2


def _load_factory(reference: str):
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("execution factory must use package.module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"execution factory {reference!r} is not callable")
    return factory


def _unused_factory(*_args):
    raise RuntimeError("execution factory is not used during validation")


if __name__ == "__main__":
    raise SystemExit(main())
