# Copyright 2026 The RLinf Authors.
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

"""Require released placements in manifest order without changing policy inputs."""

from collections.abc import Sequence
from typing import Any

ORDER_RESULT_FIELDS = (
    "order_required",
    "order_violation",
    "native_success_once",
    "ordered_completed_count",
    "order_violation_step",
    "order_violation_goal",
    "first_placement_step",
    "second_placement_step",
)


class PlacementOrderTracker:
    """Track strict first-completion order; a violation cannot be undone."""

    def __init__(self, count: int) -> None:
        if count < 2:
            raise ValueError("Ordered evaluation requires at least two subgoals.")
        self.count = count
        self.reset()

    def reset(self) -> None:
        """Clear completion history for a newly initialized episode."""
        self.step = 0
        self.next_goal = 0
        self.completion_steps = [-1] * self.count
        self.violation_step = -1
        self.violation_goal = -1

    @property
    def violated(self) -> bool:
        """Whether a future placement completed before the expected placement."""
        return self.violation_step >= 0

    @property
    def complete(self) -> bool:
        """Whether every placement completed in strict order."""
        return self.next_goal == self.count and not self.violated

    def observe(self, placements: Sequence[bool]) -> None:
        """Observe goals that hold while their respective objects are released.

        Simultaneous first completions do not establish a strict order. Previously
        completed goals may remain true while later goals complete.
        """
        if len(placements) != self.count:
            raise ValueError("Placement count differs from the task subgoals.")
        self.step += 1
        for index, placed in enumerate(placements):
            if placed and self.completion_steps[index] < 0:
                self.completion_steps[index] = self.step
        if self.violated or self.complete:
            return
        for index in range(self.next_goal + 1, self.count):
            if placements[index]:
                self.violation_step = self.step
                self.violation_goal = index
                return
        if placements[self.next_goal]:
            self.next_goal += 1


class OrderedPlacementEnv:
    """Gate native success on strict released-placement order for any policy."""

    def __init__(self, env: Any, subgoals: list[dict]) -> None:
        self.env = env
        self.domain = env
        while hasattr(self.domain, "env"):
            self.domain = self.domain.env
        self.predicates = [
            tuple(str(x).lower() for x in goal["predicate"]) for goal in subgoals
        ]
        native = [
            tuple(str(x).lower() for x in goal)
            for goal in self.domain.parsed_problem["goal_state"]
        ]
        if any(
            len(goal) != 3 or goal[0] not in {"on", "in"} for goal in self.predicates
        ):
            raise ValueError("Ordered placements require On or In predicates.")
        if len(set(self.predicates)) != len(self.predicates) or sorted(
            native
        ) != sorted(self.predicates):
            raise ValueError("Ordered subgoals must match the complete native goal.")
        self.order = PlacementOrderTracker(len(self.predicates))
        self._active = False
        self._last_obs = None
        self._native_success_once = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self) -> Any:
        """Leave scoring inactive during reset settling and goal rendering."""
        self._active = False
        self.order.reset()
        self._native_success_once = False
        self._last_obs = self.env.reset()
        return self._last_obs

    def begin_atomic_sequence(self) -> tuple:
        """Start scoring after reset settling, with existing language/goal inputs."""
        self.order.reset()
        self._native_success_once = False
        if hasattr(self.env, "begin_atomic_sequence"):
            result = self.env.begin_atomic_sequence()
            self._last_obs = result[0]
        else:
            result = (self._last_obs, self.env.language_instruction)
        self._active = True
        return result

    def check_success(self) -> bool:
        """Require ordered releases and the native joint goal at the same time."""
        return bool(self._active and self.order.complete and self.env.check_success())

    def step(self, action: Any) -> tuple:
        """Observe each simulator step, preserving the existing goal scheduler."""
        from libero.libero.envs.predicates import eval_predicate_fn

        self._last_obs, reward, done, info = self.env.step(action)
        if not self._active:
            return self._last_obs, reward, done, info
        states = self.domain.object_states_dict
        robot = self.domain.robots[0]
        placements = []
        for predicate, source, target in self.predicates:
            holds = bool(eval_predicate_fn(predicate, states[source], states[target]))
            grasped = self.domain._check_grasp(
                robot.gripper, self.domain.objects_dict[source]
            )
            placements.append(holds and not grasped)
        self.order.observe(placements)
        self._native_success_once |= bool(self.env.check_success())
        success = self.check_success()
        info = {
            **info,
            "order_required": True,
            "order_violation": self.order.violated,
            "native_success_once": self._native_success_once,
            "ordered_completed_count": self.order.next_goal,
            "order_violation_step": self.order.violation_step,
            "order_violation_goal": self.order.violation_goal,
            "first_placement_step": self.order.completion_steps[0],
            "second_placement_step": self.order.completion_steps[1],
        }
        return self._last_obs, float(success), success, info
