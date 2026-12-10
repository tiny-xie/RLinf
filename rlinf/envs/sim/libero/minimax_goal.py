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

"""Generate LIBERO subgoal images with MiniMax's reference-image edit API."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image


class MinimaxGoalError(ValueError):
    """A visual goal could not be generated; the trial must stop."""


def read_api_key(config: dict[str, Any]) -> str:
    """Read a key from the process environment or a private, single-line file."""
    key = os.environ.get("MINIMAX_API_KEY", "").strip()
    if not key:
        path = Path(config["api_key_file"]).expanduser()
        try:
            key = path.read_text().strip()
        except OSError:
            raise MinimaxGoalError(f"Cannot read MiniMax key file: {path}") from None
    if not key or "REPLACE_WITH" in key or "\n" in key:
        raise MinimaxGoalError(
            "Fill the MiniMax API key placeholder before evaluation."
        )
    return key


class MinimaxGoalGenerator:
    """Edit the current camera image once at each reached subtask boundary."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.reference_size = int(config.get("reference_size", 1024))
        if not 128 <= self.reference_size <= 8192:
            raise ValueError("MiniMax reference_size must be in [128, 8192].")
        self.output_dir = Path(config["output_dir"]) / config["context"]
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def capture_reference(self, env: Any) -> np.ndarray:
        """Render agentview at reference resolution without stepping physics.

        Match robosuite's camera-sensor convention so generate() applies the
        same LIBERO orientation correction used for the normal observation.
        This does not change camera observable resolutions or sample clocks.
        """
        import robosuite.macros as macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        image = env.sim.render(
            camera_name="agentview",
            height=self.reference_size,
            width=self.reference_size,
            depth=False,
        )
        convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        image = image[::convention].copy()
        if image.shape != (self.reference_size, self.reference_size, 3):
            raise MinimaxGoalError(
                "Reference renderer returned an unexpected image size."
            )
        return image

    def generate(
        self, raw_image: np.ndarray, subgoals: list[dict], stage: int
    ) -> np.ndarray:
        """Return an RGB goal in LIBERO's raw orientation, preserving image size.

        API input and saved PNGs use the upright training-camera orientation.
        Images are rotated back so get_libero_image performs its usual rotation.
        No simulator state is changed. Failed requests are not retried implicitly.
        """
        cfg = self.config
        api_base = cfg["api_base"].rstrip("/")
        if not api_base.startswith("https://"):
            raise MinimaxGoalError("MiniMax api_base must use HTTPS.")
        if (
            raw_image.dtype != np.uint8
            or raw_image.ndim != 3
            or raw_image.shape[2] != 3
        ):
            raise MinimaxGoalError("Expected a uint8 HxWx3 LIBERO camera image.")
        upright = Image.fromarray(raw_image[::-1, ::-1].copy())
        image_bytes = io.BytesIO()
        upright.save(image_bytes, format="PNG")
        input_png = image_bytes.getvalue()
        # Task-frame directions can differ from the upright camera image.
        # Translate only the editor instructions, preserving policy prompts.
        camera_instructions = cfg.get("camera_instruction_map", {})
        instructions = [
            camera_instructions.get(goal["prompt"], goal["prompt"]) for goal in subgoals
        ]
        completed = "; ".join(instructions[:stage]) or "none"
        prompt = cfg["prompt_template"].format(
            instruction=instructions[stage], completed=completed
        )
        spec = {
            "model": cfg["model"],
            "prompt": prompt,
            "size": cfg.get("size", "1024x1024"),
            "n": 1,
            "output_format": "png",
            "response_format": "b64_json",
        }
        digest = hashlib.sha256(
            input_png + json.dumps(spec, sort_keys=True).encode() + api_base.encode()
        ).hexdigest()[:20]
        directory = self.output_dir / f"stage{stage}_{digest}"
        directory.mkdir(parents=True, exist_ok=True)
        status_path = directory / "status.json"
        goal_path = directory / "goal_env.png"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status["status"] == "complete" and goal_path.exists():
                with Image.open(goal_path) as saved:
                    return np.asarray(saved.convert("RGB"))[::-1, ::-1].copy()
            raise MinimaxGoalError(
                f"Previous MiniMax request is incomplete; inspect {status_path}. "
                "No automatic retry was issued."
            )
        (directory / "input.png").write_bytes(input_png)
        (directory / "request.json").write_text(
            json.dumps(
                {
                    **spec,
                    "api_base": api_base,
                    "stage": stage,
                    "instruction": subgoals[stage]["prompt"],
                    "camera_instruction": instructions[stage],
                    "input_sha256": hashlib.sha256(input_png).hexdigest(),
                    "reference_resolution": list(upright.size),
                },
                indent=2,
            )
            + "\n"
        )
        key = read_api_key(cfg)
        status_path.write_text('{"status": "submitted"}\n')
        payload = {
            **spec,
            "images": [
                {
                    "image_url": "data:image/png;base64,"
                    + base64.b64encode(input_png).decode()
                }
            ],
        }
        try:
            # This API has no idempotency guarantee; do not retry POST on timeout.
            response = requests.post(
                api_base + "/v1/images/edits",
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
                timeout=(20, int(cfg.get("timeout_s", 600))),
                allow_redirects=False,
            )
            if response.status_code != 200:
                raise MinimaxGoalError(f"MiniMax returned HTTP {response.status_code}")
            result = response.json()
            data = result.get("data", [])
            if len(data) != 1 or data[0].get("error"):
                raise MinimaxGoalError("MiniMax did not return one successful image.")
            encoded = data[0].get("b64_json")
            if not isinstance(encoded, str) or not encoded:
                raise MinimaxGoalError("MiniMax response is missing b64_json.")
            encoded = (
                encoded.split(",", 1)[1] if encoded.startswith("data:") else encoded
            )
            decoded = base64.b64decode(encoded, validate=True)
            with Image.open(io.BytesIO(decoded)) as generated:
                generated.load()
                goal = generated.convert("RGB")
            if goal.width != goal.height:
                raise MinimaxGoalError(
                    "Expected a square image; refusing to distort the scene."
                )
            goal.save(directory / "goal_full.png")
            if goal.size != upright.size:
                goal = goal.resize(upright.size, Image.Resampling.BILINEAR)
            goal.save(goal_path)
            metadata = {
                "status": "complete",
                "stage": stage,
                "request_id": result.get("id", result.get("request_id")),
                "revised_prompt": data[0].get("revised_prompt"),
                "usage": result.get("usage"),
                "goal_env": str(goal_path),
            }
            status_path.write_text(json.dumps(metadata, indent=2) + "\n")
            return np.asarray(goal)[::-1, ::-1].copy()
        except Exception as error:
            # Requests may include URLs in error messages. Store only the class
            # and our controlled error text; never serialize headers or keys.
            reason = (
                str(error)
                if isinstance(error, MinimaxGoalError)
                else type(error).__name__
            )
            status_path.write_text(
                json.dumps({"status": "failed", "reason": reason}) + "\n"
            )
            raise MinimaxGoalError(
                f"MiniMax goal failed: {reason}; {status_path}"
            ) from None
