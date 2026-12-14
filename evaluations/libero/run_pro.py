# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compose a LIBERO-PRO evaluation from the actual LIBERO SFT architecture."""

import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
SFT = ROOT / "examples/sft/config"
ARCHS = (
    "prompt",
    "goal_image",
    "goal_role",
    "astar_b",
    "pi07",
    "pi07_reverse",
    "external_encoder",
)
AXES = {"position": "swap", "task": "task"}


def prepare_config(composed: DictConfig) -> DictConfig:
    """Detach Hydra's struct restrictions for the generated per-suite configs."""
    cfg = OmegaConf.create(OmegaConf.to_container(composed, resolve=False))
    missing = OmegaConf.missing_keys(cfg)
    if missing:
        raise ValueError(f"Fill in the evaluation YAML: {', '.join(sorted(missing))}")
    return cfg


def setup_runtime(cfg: DictConfig) -> None:
    """Use the PRO assets even when the training venv exports standard LIBERO."""
    pro = cfg.pro
    runtime = Path(pro.runtime).expanduser().resolve()
    config = Path(pro.config_path).expanduser().resolve()
    for path in (config / "config.yaml", runtime / "liberopro/liberopro/__init__.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path[:0] = [str(ROOT), str(runtime)]
    os.environ.update(
        LIBERO_CONFIG_PATH=str(config),
        LIBERO_TYPE="pro",
        ROBOT_PLATFORM="LIBERO",
        LIBERO_PRO_ROOT=str(Path(pro.root).expanduser().resolve()),
        LIBERO_PRO_RUNTIME=str(runtime),
        PYTHONPATH=os.pathsep.join(
            [str(ROOT), str(runtime), os.environ.get("PYTHONPATH", "")]
        ),
        OPENBLAS_NUM_THREADS="1",
        WANDB_MODE="disabled",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def load_model(cfg: DictConfig) -> DictConfig:
    """Use the selected SFT architecture, then apply explicit evaluation overrides."""
    from rlinf.models.embodiment.openpi.checkpoint import resolve_full_weights

    arch = cfg.pro.arch
    if arch not in ARCHS:
        raise ValueError(f"Expected pro.arch in {ARCHS}, got {arch}")
    overrides = OmegaConf.to_container(cfg.rollout.model, resolve=True)
    ckpt = Path(overrides["model_path"]).expanduser().resolve()
    weights = resolve_full_weights(ckpt)
    if weights is None or not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(f"No full_weights.pt found under {ckpt}")
    # The native evaluation entry point already owns a Hydra context. Temporarily
    # switch to the SFT search path, then restore it even on composition errors.
    parent = GlobalHydra.instance().hydra
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(SFT)):
            train = compose(config_name=f"libero130_{arch}_sft_openpi")
    finally:
        if parent is not None:
            GlobalHydra.instance().initialize(parent)
    model = OmegaConf.merge(
        OmegaConf.to_container(train.actor.model, resolve=True), overrides
    )
    model.model_path = str(weights)
    model.openpi.num_steps = model.num_steps
    stats = Path(model.openpi_data.norm_stats_path).expanduser().resolve()
    if not stats.is_file():
        raise FileNotFoundError(stats)
    model.openpi_data.norm_stats_path = str(stats)
    if model.openpi_data.prompt_mode not in ("original", "fix", "mask"):
        raise ValueError("Expected prompt_mode original, fix or mask")
    if (
        not model.openpi_data.use_goal_image
        and model.openpi_data.prompt_mode != "original"
    ):
        raise ValueError("The language baseline requires original instructions.")
    return model


def prepare_suite(
    axis: str, mode: str, folder: Path, model: DictConfig, source: DictConfig
) -> DictConfig:
    """Resolve portable BDDL, initial-state and pose references for one suite."""
    cfg = deepcopy(source)
    cfg.runner.logger.log_path = str(folder)
    cfg.runner.logger.experiment_name = folder.name
    cfg.rollout.model = model
    ev = cfg.env.eval
    ev.goal_image.enabled = model.openpi_data.use_goal_image
    cap_path = (ROOT / ev.goal_image.cap_path).resolve(strict=True)
    ev.goal_image.cap_path = str(cap_path)
    cap = json.loads(cap_path.read_text())
    if cap["version"] != 1:
        raise ValueError(f"Unsupported CaP version in {cap_path}")
    manifest = cap["suites"][axis]
    release = Path(os.environ["LIBERO_PRO_ROOT"]) / "release"
    tasks = manifest["tasks"]
    if len(tasks) != 40 or any(t["initial_state_count"] != 50 for t in tasks):
        raise ValueError("Expected 40 tasks with 50 states each")
    for i, task in enumerate(tasks):
        for name in ("bddl_file", "initial_states"):
            task[name] = str((release / task[name]).resolve(strict=True))
        options = task[mode]
        if mode == "split" and not cfg.pro.split_pnp_prompt:
            options["stage_prompts"] = task["joint"]["stage_prompts"]
        del task["joint"], task["split"]
        if ev.goal_image.enabled:
            for stage in (options, *options.get("pick_subgoals", {}).values()):
                if stage["pose_library"] not in cap["pose_libraries"]:
                    raise ValueError(
                        f"Unknown pose library for {axis} task {i}: {stage['pose_library']}"
                    )
            ev.goal_image.task_overrides[str(i)] = options
    ev.rollout_epoch = 2000 // ev.total_num_envs
    ev.custom_task_manifest = str(folder / "manifest.json")
    Path(ev.custom_task_manifest).write_text(json.dumps(manifest, indent=2))
    OmegaConf.resolve(cfg)
    del cfg.pro
    OmegaConf.save(cfg, folder / "eval.yaml")
    return cfg


def run_suite(folder: Path, axis: str) -> bool:
    """Run one isolated evaluation and check exact coverage of task/trial pairs."""
    command = [
        sys.executable,
        "-u",
        str(ROOT / "evaluations/eval_embodied_agent.py"),
        "--config-path",
        str(folder),
        "--config-name",
        "eval",
        "hydra.run.dir=.",
        "hydra.output_subdir=null",
        "hydra/job_logging=stdout",
    ]
    env = dict(os.environ, LIBERO_SUFFIX=AXES[axis], LIBERO_PERTURBATION=AXES[axis])
    with (folder / "eval_embodiment.log").open("w") as log:
        with subprocess.Popen(
            command,
            env=env,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc:
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
            status = proc.wait()
    results = folder / "episode_results"
    records = [
        json.loads(line)
        for path in results.glob("env_rank_*_stage_*.jsonl")
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    actual = {(r["task_id"], r["trial_id"]) for r in records}
    expected = {(i, j) for i in range(40) for j in range(50)}
    if status or len(records) != len(expected) or actual != expected:
        print(
            f"[incomplete] {folder.name} exit={status} unique={len(actual & expected)}/2000"
        )
        return False
    wins = sum(bool(r["success_once"]) for r in records)
    failures = sum(bool(r.get("goal_generation_failed")) for r in records)
    retries = sum(bool(r.get("pro_reset_retried")) for r in records)
    print(
        f"[done] {folder.name} success_once={wins}/2000 ({wins / 2000:.2%}) goal_failures={failures} reset_retries={retries}"
    )
    return True


def run_pro(composed: DictConfig) -> None:
    """Dispatch the suites requested through the native RLinf eval entry point."""
    cfg = prepare_config(composed)
    pro = cfg.pro
    if pro.suite not in (*AXES, "both") or pro.pnp not in ("joint", "split", "both"):
        raise ValueError("Expected suite position/task/both and pnp joint/split/both")
    n = cfg.env.eval.total_num_envs
    if not isinstance(n, int) or n <= 0 or 2000 % n:
        raise ValueError("env.eval.total_num_envs must be a positive divisor of 2000")
    if cfg.runner.eval_rounds != 1 or not cfg.env.eval.save_episode_results:
        raise ValueError(
            "Coverage checks require one round with save_episode_results enabled."
        )
    if cfg.env.eval.num_steps_wait < 1:
        raise ValueError("num_steps_wait must be positive")
    setup_runtime(cfg)
    model = load_model(cfg)
    axes = list(AXES) if pro.suite == "both" else [pro.suite]
    modes = ["joint", "split"] if pro.pnp == "both" else [pro.pnp]
    if not model.openpi_data.use_goal_image:
        modes = ["joint"]
    print(
        f"[LIBERO-PRO] suites={','.join(axes)} arch={pro.arch} seed={cfg.env.eval.seed}"
    )
    print(f"[model] {model.model_path} stats={model.openpi_data.norm_stats_path}")
    if pro.check_only:
        with tempfile.TemporaryDirectory() as tmp:
            evaluate(Path(tmp), axes, modes, model, cfg)
        return
    output = Path(cfg.runner.logger.log_path).expanduser().resolve()
    output.mkdir(exist_ok=True, parents=True)
    OmegaConf.save(cfg, output / "config.yaml")
    print(f"[logs] {output}")
    evaluate(output, axes, modes, model, cfg)


def evaluate(
    output: Path,
    axes: list[str],
    modes: list[str],
    model: DictConfig,
    source: DictConfig,
) -> None:
    failed = []
    for mode in modes:
        for axis in axes:
            folder = output / f"{axis}_{mode}"
            folder.mkdir()
            cfg = prepare_suite(axis, mode, folder, model, source)
            print(
                f"[plan] {folder.name} {cfg.env.eval.total_num_envs} envs x {cfg.env.eval.rollout_epoch} batches, goal={cfg.env.eval.goal_image.enabled}"
            )
            if not source.pro.check_only and not run_suite(folder, axis):
                failed.append(folder.name)
    if failed:
        raise RuntimeError(f"Incomplete LIBERO-PRO suites: {', '.join(failed)}")
