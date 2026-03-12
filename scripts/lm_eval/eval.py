"""
Evaluate Megatron-Bridge models using lm-evaluation-harness with EvalHarnessAdaptor.

Usage:
    torchrun --nproc_per_node=8 scripts/lm_eval/eval.py \
        --load /path/to/checkpoint \
        --tasks hellaswag,arc_easy \
        --batch-size 1 \
        --output-path eval_results.json \
        model.expert_model_parallel_size=8 \
        model.tensor_model_parallel_size=1

Any extra positional arguments are treated as Hydra-style dot-list overrides applied
on top of the run_config.yaml loaded from the checkpoint. This allows changing
parallelism (EP, TP, PP) or other settings without modifying the checkpoint config.
"""
import argparse
import json
import logging
import os

import numpy as np
import torch

try:
    from lm_eval import evaluator
except ImportError:
    raise ImportError("Please install the lm-eval-harness package: pip install lm-eval==0.4.9.2")

from megatron.bridge.training.checkpointing import read_metadata
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.instantiate_utils import InstantiationMode
from megatron.bridge.training.utils.checkpoint_utils import (
    get_checkpoint_name,
    get_checkpoint_run_config_filename,
    get_checkpoint_tracker_filename,
    read_run_config,
)
from megatron.bridge.training.utils.omegaconf_utils import parse_hydra_overrides
from omegaconf import OmegaConf
from lm_evaluate import EvalHarnessAdaptor


logger = logging.getLogger(__name__)


def _strip_computed_fields(d: dict) -> dict:
    """Recursively remove fields that were saved to YAML but have init=False in their dataclass.

    run_config.yaml persists computed fields (e.g. lr_decay_steps, split_matrix) that cannot
    be passed to the dataclass constructor. instantiate_node passes all YAML keys as kwargs,
    causing a TypeError in LENIENT mode which silently returns None for the whole sub-config.
    """
    from dataclasses import fields as dc_fields, is_dataclass
    from megatron.bridge.utils.instantiate_utils import _resolve_target

    if not isinstance(d, dict):
        return d

    result = {}
    target_cls = None
    if "_target_" in d:
        try:
            target_cls = _resolve_target(d["_target_"], "", check_callable=False)
        except Exception:
            pass

    skip = set()
    if target_cls is not None and is_dataclass(target_cls):
        skip = {f.name for f in dc_fields(target_cls) if not f.init}

    for k, v in d.items():
        if k in skip:
            continue
        if isinstance(v, dict):
            result[k] = _strip_computed_fields(v)
        elif isinstance(v, list):
            result[k] = [_strip_computed_fields(i) if isinstance(i, dict) else i for i in v]
        else:
            result[k] = v
    return result


def parse_eval_args():
    """Parse eval-specific args."""
    parser = argparse.ArgumentParser(
        description="Evaluate a Megatron-Bridge checkpoint with lm-evaluation-harness",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--load", required=True, help="Path to Megatron-Bridge checkpoint base directory")
    parser.add_argument("--iteration", type=int, default=None, help="Specific iteration to evaluate (skips tracker file). If not set, reads latest_checkpointed_iteration.txt")
    parser.add_argument("--tasks", default="hellaswag,arc_easy,winogrande", help="Comma-separated lm-eval task names")
    parser.add_argument("--batch-size", type=int, default=1, help="Evaluation batch size")
    parser.add_argument("--output-path", default="eval_results.json", help="Path to write JSON results")
    parser.add_argument("--wandb-project", default=None, help="W&B project name to log results to")
    parser.add_argument("--wandb-run-name", default=None, help="W&B run name")
    parser.add_argument("--tokens-consumed", type=int, default=0, help="Number of tokens consumed at this checkpoint (iter * seq_len * gbs)")

    args, cli_overrides = parser.parse_known_args()
    return args, cli_overrides


def build_config(checkpoint_load_dir: str, cli_overrides: list[str], iteration: int | None = None) -> ConfigContainer:
    """Reconstruct a ConfigContainer from the run_config.yaml saved inside the checkpoint.

    Any cli_overrides (Hydra dot-list syntax, e.g. model.expert_model_parallel_size=8)
    are applied on top of the checkpoint config, allowing parallelism to be changed.

    If iteration is provided, that specific iter_XXXXXXX folder is used directly.
    Otherwise the tracker file (latest_checkpointed_iteration.txt) is read.
    """
    if iteration is not None:
        checkpoint_name = get_checkpoint_name(checkpoint_load_dir, iteration)
    else:
        tracker_file = get_checkpoint_tracker_filename(checkpoint_load_dir)
        if not os.path.exists(tracker_file):
            raise FileNotFoundError(
                f"No checkpoint tracker file found at {tracker_file}. "
                f"Is '{checkpoint_load_dir}' a valid Megatron-Bridge checkpoint directory?"
            )
        iteration, release = read_metadata(tracker_file)
        checkpoint_name = get_checkpoint_name(checkpoint_load_dir, iteration, release=release)
    run_config_path = get_checkpoint_run_config_filename(checkpoint_name)

    if not os.path.exists(run_config_path):
        raise FileNotFoundError(
            f"run_config.yaml not found at {run_config_path}. "
            "Cannot reconstruct config from checkpoint."
        )

    run_config = read_run_config(run_config_path)
    logger.info(f"Loaded run_config.yaml from {run_config_path}")

    # Apply overrides before constructing the ConfigContainer
    if cli_overrides:
        omega_conf = OmegaConf.create(run_config)
        omega_conf = parse_hydra_overrides(omega_conf, cli_overrides)
        run_config = OmegaConf.to_container(omega_conf, resolve=True)

    # Strip init=False (computed) fields saved in the YAML — they cannot be passed to constructors
    run_config = _strip_computed_fields(run_config)

    cfg = ConfigContainer.from_dict(run_config, mode=InstantiationMode.LENIENT)

    # Point load dir at the provided checkpoint; disable saving and logging during eval
    cfg.checkpoint.load = checkpoint_load_dir
    if iteration is not None:
        cfg.checkpoint.ckpt_step = iteration
    cfg.checkpoint.save = None
    cfg.checkpoint.save_interval = None
    cfg.logger.wandb_project = None

    # Switch to alltoall dispatcher for eval (deepep/flex requires specific EP setup)
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = None

    # Disable comm overlap features that require EP>1 when running with EP=1
    if cfg.model.expert_model_parallel_size <= 1:
        cfg.model.overlap_moe_expert_parallel_comm = False
        if cfg.comm_overlap is not None:
            cfg.comm_overlap.overlap_moe_expert_parallel_comm = False

    return cfg


def main():
    """Entry point for Megatron-Bridge lm-eval evaluation."""
    args, cli_overrides = parse_eval_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = build_config(args.load, cli_overrides, iteration=args.iteration)

    lm_obj = EvalHarnessAdaptor(
        cfg=cfg,
        batch_size=args.batch_size,
    )

    tasks = args.tasks.split(",")

    all_results = {"results": {}, "configs": {}}
    for task in tasks:
        results = evaluator.simple_evaluate(
            model=lm_obj,
            tasks=[task],
            batch_size=args.batch_size,
        )
        if results:
            all_results["results"].update(results.get("results", {}))
            all_results["configs"].update(results.get("configs", {}))

    if lm_obj.is_main:
        if not all_results["results"]:
            print("Warning: No results returned from evaluation")
            return

        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        for task in tasks:
            if task in all_results["results"]:
                print(f"\n{task}:")
                for metric, value in all_results["results"][task].items():
                    if not metric.startswith("alias"):
                        print(f"  {metric}: {value}")

        def handle_non_serializable(o):
            if isinstance(o, (np.int64, np.int32)):
                return int(o)
            elif isinstance(o, set):
                return list(o)
            return str(o)

        all_results["model_info"] = {"model_path": args.load, "tokens_consumed": args.tokens_consumed}

        output_dir = os.path.dirname(args.output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(args.output_path, "w") as f:
            json.dump(all_results, f, indent=2, default=handle_non_serializable, ensure_ascii=False)
        print(f"\nResults saved to: {args.output_path}")

        if args.wandb_project:
            try:
                import wandb

                # Derive a stable run id from the run name so that multiple checkpoint
                # evaluations (each a separate process) all log into the same W&B run.
                stable_id = None
                if args.wandb_run_name:
                    import hashlib
                    stable_id = hashlib.md5(args.wandb_run_name.encode()).hexdigest()[:16]

                run = wandb.init(
                    project=args.wandb_project,
                    id=stable_id,
                    name=args.wandb_run_name,
                    resume="allow",
                    config={"model_path": args.load, "tasks": args.tasks},
                )
                # Flatten task metrics into a single dict and log at iteration step
                log_dict = {}
                for task, metrics in all_results["results"].items():
                    for metric, value in metrics.items():
                        if not metric.startswith("alias") and isinstance(value, (int, float)):
                            log_dict[f"eval/{task}/{metric}"] = value
                if args.tokens_consumed > 0:
                    log_dict["tokens_consumed"] = args.tokens_consumed
                step = args.iteration
                wandb.log(log_dict, step=step)
                run.finish()
                print(f"Results logged to W&B project '{args.wandb_project}' (step={step})")
            except Exception as e:
                print(f"Warning: W&B logging failed: {e}")


if __name__ == "__main__":
    main()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
