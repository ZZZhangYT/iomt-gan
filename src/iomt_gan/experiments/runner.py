"""Resumable experiment grid. A failed run is logged and the rest continue."""
from __future__ import annotations

import argparse
from typing import Callable, Iterable

from ..config import load_config
from ..utils import ResultStore, get_logger

log = get_logger()


def common_args(description: str, datasets: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="*", help="default: all seeds in the config")
    parser.add_argument("--force", action="store_true", help="repeat runs that already exist")
    if datasets:
        parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--methods", nargs="*")
    return parser


def run_grid(
    cfg: dict,
    experiment: str,
    datasets: Iterable[str],
    methods: Iterable[str],
    seeds: Iterable[int],
    run_one: Callable[[dict, str, str, int], dict],
    force: bool = False,
) -> int:
    store = ResultStore(cfg, experiment)
    failed = 0
    for dataset in datasets:
        for method in methods:
            for seed in seeds:
                name = f"{experiment}/{dataset}/{method}/seed_{seed}"
                if not force and store.is_complete(dataset, method, seed):
                    log.info("Skip %s", name)
                    continue
                log.info("Run  %s", name)
                try:
                    store.save(dataset, method, seed, run_one(cfg, dataset, method, seed))
                except Exception as error:  # the failure is recorded, then the grid continues
                    log.exception("Failed %s", name)
                    store.log_failure(dataset, method, seed, error)
                    failed += 1
    return failed


def config_from(args) -> dict:
    return load_config(args.config)
