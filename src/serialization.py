from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import json
import jax
import re

from src.optimizer import Prebasis, Representation


def array_safe_dict_factory(data: dict):
    return {k: v.tolist() if isinstance(v, jax.Array) else v for k, v in data}

def save_prebasis_callback(
    results_dir: Path,
    prebasis: Prebasis,
    epoch_num: int,
    **kwargs,
):
    if epoch_num != 0:
        return
    with open(results_dir / "prebasis.json", "w") as file:
        json.dump(asdict(prebasis, dict_factory=array_safe_dict_factory), file)

def save_iterate_callback(
    results_dir: Path,
    h: Representation,
    epoch_num: int,
    iterate_callback_period: int,
    **kwargs,
):
    if (epoch_num % iterate_callback_period != 0) and (epoch_num != 1):
        return
    with open(results_dir / f"iterate{epoch_num:05}.json", "w") as file:
        json.dump(asdict(h, dict_factory=array_safe_dict_factory), file)

def save_loss_callback(
    results_dir: Path,
    epoch_num: Path,
    loss: float,
    distance_to_sol: float,
    loss_callback_period: float,
    **kwargs,
):
    if (epoch_num % loss_callback_period != 0) and (epoch_num != 1):
        return
    with open(results_dir / f"loss{epoch_num:05}.json", "w") as file:
        if distance_to_sol is None:
            json.dump({"loss": loss}, file)
        else:
            json.dump({"loss": loss, "distance to solution": distance_to_sol}, file)

def save_optimization_path_callback(
    results_dir: Path,
    end: bool = False,
    optimization_path: List[Representation] = [],
    **kwargs,
):
    if not end:
        return
    with open(results_dir / "optimization_path.json", "w") as file:
        print("Saving optimization path")
        json.dump({"path": [h.coefficients.tolist() for h in optimization_path]}, file)

def get_last(what: str, dir: Path) -> Tuple[dict, int]:
    what_files = dir.glob(f"{what}*.json")
    def get_what_num(filepath):
        match = re.search(fr"{what}(\d+)\.json", filepath.name)
        return int(match.group(1)) if match else -1
    latest_what_file = max(what_files, key=get_what_num)
    last_num = get_what_num(latest_what_file)
    with open(latest_what_file, "r") as file:
        what_data = json.load(file)
    return what_data, last_num

DEFAULT_CALLBACKS = [
    save_prebasis_callback,
    save_iterate_callback,
    save_loss_callback,
    save_optimization_path_callback
]
