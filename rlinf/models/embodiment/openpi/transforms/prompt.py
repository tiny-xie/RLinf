# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Task-language controls for the OpenPI SFT and inference transforms."""

import dataclasses

import numpy as np
import openpi.transforms as transforms


@dataclasses.dataclass(frozen=True)
class _ControlledPrompt:
    """Keep state tokenization identical to OpenPI, independent of task length."""

    tokenize: transforms.TokenizePrompt
    fixed_prompt: str | None
    state_prefix: tuple[int, ...] = ()

    def __call__(self, data: dict) -> dict:
        # Never tokenize the hidden task. Its length would move the state tokens.
        result = self.tokenize({**data, "prompt": self.fixed_prompt or ""})
        if self.fixed_prompt is not None:
            return result

        tokens = result["tokenized_prompt"]
        valid = result["tokenized_prompt_mask"]
        if self.tokenize.discrete_state_input:
            # OpenPI encodes "Task: , State: ...;\nAction: " for an empty task.
            # Mask BOS and the empty task field, retaining State and Action.
            n = len(self.state_prefix)
            if not np.array_equal(tokens[:n], self.state_prefix) or not valid[n:].any():
                raise ValueError("Cannot isolate the OpenPI state tokens from the task")
        else:
            n = len(tokens)
        tokens[:n] = 0
        valid[:n] = False
        return result


def configure_prompt(
    group: transforms.Group, mode: str | None, fixed_prompt: str | None
) -> transforms.Group:
    """Configure task conditioning while preserving legacy configs without a mode."""
    if mode is None or mode == "original":
        return group
    if mode not in ("fix", "mask"):
        raise ValueError("prompt_mode must be original, fix or mask")
    if mode == "fix" and (
        not isinstance(fixed_prompt, str) or not fixed_prompt.strip()
    ):
        raise ValueError("prompt_mode=fix requires a nonempty fixed_prompt")

    inputs = list(group.inputs)
    indices = [
        i
        for i, item in enumerate(inputs)
        if isinstance(item, transforms.TokenizePrompt)
    ]
    if len(indices) != 1:
        raise ValueError("Expected exactly one OpenPI TokenizePrompt transform")
    idx = indices[0]
    tokenize = inputs[idx]
    prefix = ()
    if mode == "mask" and tokenize.discrete_state_input:
        prefix = tuple(tokenize.tokenizer._tokenizer.encode("Task: ,", add_bos=True))
    inputs[idx] = _ControlledPrompt(
        tokenize, fixed_prompt if mode == "fix" else None, prefix
    )
    return dataclasses.replace(group, inputs=inputs)
