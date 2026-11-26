"""Bounded end-to-end smoke test of dynamic transport and local supervision."""
from pathlib import Path
import argparse

from .config import load_config
from .train import train
from .evaluate import evaluate
from .evaluate_dynamic import evaluate as challenge
from .utils import save_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--core-case", choices=list("ABCDE"))
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    cfg = load_config(package / "config.yaml")
    cfg.uot.cost_mode = "cpet_dynamic"
    cfg.uot.candidate_mode = "fixed_cpet"
    cfg.training.local_flow_support = True
    cfg.training.cycle_objective = "legacy_flow_matching"
    if args.core_case:
        from .run_dynamic_suite import core_configuration
        core_configuration(cfg, args.core_case)
    path = package / "runs" / (args.run_id + "_input.yaml")
    if path.exists():
        raise FileExistsError(path)
    save_yaml(path, cfg.to_dict())
    run = train(str(path), args.run_id, smoke=True)
    evaluate(run)
    challenge(run, maximum=4)
    print(f"PREFLIGHT PASSED {run}", flush=True)


if __name__ == "__main__":
    main()
