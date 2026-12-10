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

import time
import typing

from omegaconf import OmegaConf

from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.eval_episode_results import summarize_libero_episodes
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table

if typing.TYPE_CHECKING:
    from omegaconf.dictconfig import DictConfig

    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


class EmbodiedEvalRunner:
    def __init__(
        self,
        cfg: "DictConfig",
        rollout: "MultiStepRolloutWorker",
        env: "EnvWorker",
        run_timer=None,
    ):
        self.eval_rounds = cfg.runner.get("eval_rounds", 1)
        if (
            not isinstance(self.eval_rounds, int)
            or isinstance(self.eval_rounds, bool)
            or self.eval_rounds < 1
        ):
            raise ValueError("runner.eval_rounds must be a positive integer.")

        self.cfg = cfg
        self.rollout = rollout
        self.env = env

        # Data channels
        self.env_channel = Channel.create("Env")
        self.rollout_channel = Channel.create("Rollout")

        # this timer checks if we should stop training
        self.run_timer = run_timer

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)
        self.metric_logger = MetricLogger(cfg)

        self.logger = get_logger()

    def init_workers(self):
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()

        rollout_handle.wait()
        env_handle.wait()

    def evaluate(self):
        # Channel direction convention (names follow the receiver, not the sender):
        #   rollout_channel: env -> rollout  (env sends obs/RTC requests, rollout receives)
        #   env_channel:     rollout -> env  (rollout sends actions/RTC responses, env receives)
        env_handle: Handle = self.env.evaluate(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
        )
        rollout_handle: Handle = self.rollout.evaluate(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )

        env_results = env_handle.wait()
        env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)
        if not env_decoupled_mode:
            rollout_results = rollout_handle.wait()
            rollout_metrics_list = [
                results for results in rollout_results if results is not None
            ]
            rollout_metrics = compute_evaluate_metrics(rollout_metrics_list)
            rollout_metrics.pop("num_trajectories", None)
        else:
            rollout_metrics = {}

        env_metrics_list = [results for results in env_results if results is not None]
        eval_metrics = compute_evaluate_metrics(env_metrics_list)
        eval_metrics.update(rollout_metrics)
        return eval_metrics

    def _summarize_episode_results(self) -> None:
        """Write per-task rates after each round, retaining individual outcomes."""
        if (
            OmegaConf.select(self.cfg, "env.eval.env_type") != "libero"
            or OmegaConf.select(self.cfg, "env.eval.auto_reset", default=False)
            or not OmegaConf.select(
                self.cfg, "env.eval.save_episode_results", default=True
            )
        ):
            return
        summary = summarize_libero_episodes(
            self.cfg.runner.logger.log_path,
            OmegaConf.select(self.cfg, "env.eval.custom_task_manifest"),
            OmegaConf.select(self.cfg, "rollout.model.model_path"),
        )
        if summary is not None:
            latest = summary["rounds"][-1]
            for task in latest["tasks"]:
                rate = (
                    "-"
                    if task["success_rate"] is None
                    else f"{task['success_rate']:.2%}"
                )
                self.logger.info(
                    "Round %s | task %02d %s | success_once=%d/%d (%s)",
                    latest["eval_round"],
                    task["task_id"],
                    task["task_key"],
                    task["successes"],
                    task["episodes"],
                    rate,
                )

    def run(self) -> None:
        """Run evaluation rounds and log each result before starting the next."""
        start_time = time.time()
        try:
            for step in range(self.eval_rounds):
                eval_metrics = self.evaluate()
                self._summarize_episode_results()
                eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                if self.eval_rounds > 1:
                    eval_metrics["eval/round"] = step + 1
                self.logger.info(eval_metrics)
                self.metric_logger.log(step=step, data=eval_metrics)
                print_metrics_table(
                    step=step,
                    total_steps=self.eval_rounds,
                    start_time=start_time,
                    metrics=eval_metrics,
                    log_path=self.metric_logger.log_path,
                )
        except BaseException:
            try:
                self._summarize_episode_results()
            except Exception:
                self.logger.exception("Could not summarize completed LIBERO episodes")
            raise
        finally:
            self.metric_logger.finish()
