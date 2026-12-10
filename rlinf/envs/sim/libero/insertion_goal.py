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

"""Render held insertion targets using demonstration grasps and the live scene.

The pose solver and state-preservation logic are shared in behavior with the
validated PRO renderer. This module has no dependency on a PRO installation.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any, Iterator

import mujoco
import numpy as np
from libero.libero.envs.predicates import eval_predicate_fn
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from scipy.spatial.transform import Rotation


def load_insertion_goal_profiles(
    path: str, predicates: list[tuple[str, ...]]
) -> list[dict]:
    """Load one demonstrated grasp and insertion profile per manifest subgoal."""
    library = json.loads(Path(path).read_text())
    if library.get("version") != 1:
        raise ValueError("Insertion goal library must have version 1.")
    result = []
    for index, predicate in enumerate(predicates):
        if predicate[0] != "in":
            raise ValueError("Held insertion goals require In predicates.")
        key = "|".join(predicate)
        profile = deepcopy(library["profiles"][key])
        if profile["kind"] not in {"held_insertion", "placed_insertion"}:
            raise ValueError(f"Unsupported insertion profile: {key}")
        profile["grasp_template"] = library["grasps"][profile["grasp_template_key"]]
        profile["repack_sources"] = [
            item[1] for item in predicates[:index] if item[2] == predicate[2]
        ]
        result.append(profile)
    return result


def predicate_holds(env: Any, goal: tuple[str, ...]) -> bool:
    """Evaluate the simulator's native predicate."""
    states = env.env.object_states_dict
    return bool(eval_predicate_fn(goal[0], *(states[name] for name in goal[1:])))


def state_transform(env: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return a named object or region frame in world coordinates."""
    state = env.env.object_states_dict[name]
    if state.object_state_type == "site":
        return env.sim.data.get_site_xpos(name).copy(), env.sim.data.get_site_xmat(
            name
        ).copy()
    body = env.env.get_object(name).root_body
    return env.sim.data.get_body_xpos(body).copy(), env.sim.data.get_body_xmat(
        body
    ).copy()


def _free_joint_address(env: Any, name: str) -> tuple[int, int]:
    obj = env.env.get_object(name)
    for joint in obj.joints:
        address = env.sim.model.get_joint_qpos_addr(joint)
        if isinstance(address, tuple) and address[1] - address[0] == 7:
            return address
    raise ValueError(f"Visual placement requires a free object: {name}")


def _set_body_pose(
    env: Any, name: str, position: np.ndarray, rotation: np.ndarray
) -> None:
    start, end = _free_joint_address(env, name)
    quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
    env.sim.data.qpos[start:end] = np.r_[position, quat]
    env.sim.forward()


def _has_bad_contact(env: Any, source: str, target_owner: str) -> bool:
    rob = env.env
    source_ids = {
        env.sim.model.geom_name2id(g) for g in rob.get_object(source).contact_geoms
    }
    target_object = rob.get_object(target_owner)
    if target_object is None:
        # Workspace regions belong to the arena rather than an object model.
        table_bodies = {
            i
            for i, name in enumerate(env.sim.model.body_names)
            if name and "table" in name
        }
        for body_id, parent_id in enumerate(env.sim.model.body_parentid):
            if parent_id in table_bodies:
                table_bodies.add(body_id)
        target_ids = {
            i
            for i, body_id in enumerate(env.sim.model.geom_bodyid)
            if body_id in table_bodies
        }
    else:
        target_ids = {
            env.sim.model.geom_name2id(g) for g in target_object.contact_geoms
        }
    robot_ids = {
        env.sim.model.geom_name2id(g)
        for g in env.robots[0].robot_model.contact_geoms
        + env.robots[0].gripper.contact_geoms
    }
    has_target_contact = False
    for contact in env.sim.data.contact[: env.sim.data.ncon]:
        pair = {contact.geom1, contact.geom2}
        if not pair.intersection(source_ids):
            continue
        other = pair - source_ids
        if not other or other.intersection(robot_ids):
            continue
        if other.intersection(target_ids):
            has_target_contact = True
        tolerance = -0.003 if other.intersection(target_ids) else -0.0005
        if contact.dist < tolerance:
            return True
    # Native tabletop regions only test the object's center, so explicitly
    # reject floating targets even if the region predicate already succeeds.
    return target_object is None and not has_target_contact


def set_robot_goal_pose(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Retarget the demonstration endpoint using damped Jacobian IK."""
    robot, sim = env.robots[0], env.sim
    reference = goal[1]
    origin, frame = state_transform(env, reference)
    position = origin + frame @ np.asarray(template["eef_position_in_reference"])
    rotation = frame @ np.asarray(template["eef_rotation_in_reference"])
    qidx = np.asarray(robot._ref_joint_pos_indexes)
    vidx = np.asarray(robot._ref_joint_vel_indexes)
    limits = np.asarray(
        [
            sim.model.jnt_range[sim.model.joint_name2id(j)]
            for j in robot.robot_model.joints
        ]
    )
    site = sim.model.site_id2name(robot.eef_site_id)
    start = sim.data.qpos[qidx].copy()
    best = None
    seeds = [np.asarray(template["arm_qpos"]), start]
    # The transferred demonstration may use another IK branch. Fixed restart
    # seeds avoid tying the synthetic goal to the current arm configuration.
    rng = np.random.default_rng(0)
    seeds.extend(rng.uniform(limits[:, 0] + 0.05, limits[:, 1] - 0.05, (8, len(qidx))))
    for seed in seeds:
        sim.data.qpos[qidx] = np.clip(seed, limits[:, 0], limits[:, 1])
        for _ in range(180):
            sim.forward()
            dp = position - sim.data.get_site_xpos(site)
            dr = Rotation.from_matrix(
                rotation @ sim.data.get_site_xmat(site).T
            ).as_rotvec()
            score = np.linalg.norm(dp) + 0.1 * np.linalg.norm(dr)
            if best is None or score < best[0]:
                best = (
                    score,
                    sim.data.qpos[qidx].copy(),
                    float(np.linalg.norm(dp)),
                    float(np.linalg.norm(dr)),
                )
            if np.linalg.norm(dp) < 0.002 and np.linalg.norm(dr) < 0.03:
                break
            jac = np.vstack(
                (
                    sim.data.get_site_jacp(site).reshape(3, -1)[:, vidx],
                    0.3 * sim.data.get_site_jacr(site).reshape(3, -1)[:, vidx],
                )
            )
            error = np.r_[dp, 0.3 * dr]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), error)
            sim.data.qpos[qidx] = np.clip(
                sim.data.qpos[qidx] + np.clip(dq, -0.15, 0.15),
                limits[:, 0] + 1e-5,
                limits[:, 1] - 1e-5,
            )
        if best[2] < 0.005 and best[3] < 0.08:
            break
    if best[2] > 0.02 or best[3] > 0.25:
        raise ValueError(
            f"Goal robot IK failed for {goal}: position={best[2]:.4f} m, rotation={best[3]:.3f} rad, target={position.tolist()}"
        )
    sim.data.qpos[qidx] = best[1]
    sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = template["gripper_qpos"]
    sim.forward()
    return {
        "position_error": best[2],
        "rotation_error": best[3],
        "template": template["source_task"],
    }


def render_goal_state(env: Any, height: int, width: int) -> np.ndarray:
    """Render the current endpoint without changing observation sampling clocks."""
    env._post_process()
    convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    image = env.sim.render(
        camera_name="agentview", height=height, width=width, depth=False
    )
    return image[::convention].copy()


@contextmanager
def preserve_simulation(env: Any) -> Iterator[None]:
    """Restore integration state and fixture/visual model data after rendering."""
    sim = env.sim
    model, data = sim.model._model, sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    model_arrays = {
        name: getattr(sim.model, name).copy()
        for name in ("body_pos", "body_quat", "site_rgba")
    }
    visual_properties = [
        (obj, deepcopy(obj.object_properties["vis_site_names"]))
        for obj in (*env.env.objects_dict.values(), *env.env.fixtures_dict.values())
        if "vis_site_names" in obj.object_properties
    ]
    try:
        yield
    finally:
        for obj, values in visual_properties:
            obj.object_properties["vis_site_names"].clear()
            obj.object_properties["vis_site_names"].update(values)
        for name, values in model_arrays.items():
            getattr(sim.model, name)[:] = values
        mujoco.mj_setState(model, data, state, spec)
        sim.forward()
        # Forward recomputes derived quantities; restore integration inputs
        # again so warm starts and applied forces remain exactly unchanged.
        mujoco.mj_setState(model, data, state, spec)


def _set_held_insertion(env: Any, goal: tuple[str, ...], profile: dict) -> dict:
    """Pose a held object at an insertion waypoint using a recorded grasp.

    The target heading follows the live container, but vertical offsets and
    upright reference remains world-aligned. Some caddy regions have an
    inverted Z axis. A profile may retain the demonstrated object's tilt or
    lift it above the region. ``object_rotation_reference=current`` applies the
    requested tilt to the live object's orientation in the container frame.
    Optional ``fallback_lift_offsets`` retry the same demonstrated grasp above
    existing basket contents after all original candidates have failed.
    Pre-release previews change only the rendered image, not stage completion
    or the benchmark reward.
    """
    if goal[0] != "in":
        raise ValueError(f"Held insertion requires an in predicate: {goal}")
    source, target = goal[1:]
    origin, frame = state_transform(env, target)
    heading = np.arctan2(frame[1, 0], frame[0, 0])
    upright_frame = Rotation.from_euler("z", heading).as_matrix()
    owner = getattr(env.env.object_states_dict[target], "parent_name", target)
    robot = env.robots[0]
    obj = env.env.get_object(source)
    before = env.get_sim_state().copy()
    grasp_template = profile["grasp_template"]
    object_rotation = np.asarray(profile.get("object_rotation", np.eye(3)))
    rotation_reference = profile.get("object_rotation_reference", "target")
    if rotation_reference not in {"target", "current"}:
        raise ValueError(f"Unsupported object rotation reference: {rotation_reference}")
    current_rotation = (
        upright_frame.T @ state_transform(env, source)[1]
        if rotation_reference == "current"
        else np.eye(3)
    )
    clearance = profile.get("clearance_above_region")
    if clearance is not None:
        size = np.asarray(env.env.object_sites_dict[target].size)
        region_top = origin[2] + np.abs(frame[2]) @ size
        # Conservative object extent keeps the whole object above the rim,
        # including thin boxes whose demonstration rotates them onto an edge.
        extent = max(
            np.linalg.norm(obj.bottom_offset),
            np.linalg.norm(obj.top_offset),
            float(obj.horizontal_radius),
        )
    errors = []
    lifts = (0.0, *profile.get("fallback_lift_offsets", ()))
    for lift, offset in product(lifts, profile["position_offsets"]):
        for yaw in profile["yaw_degrees"]:
            env.set_state(before)
            env.sim.forward()
            rotation = (
                (
                    upright_frame
                    @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                )
                @ object_rotation
                @ current_rotation
            )
            position = origin + upright_frame @ np.asarray(offset)
            if clearance is not None:
                position[2] = region_top + extent + float(clearance)
            position[2] += lift
            _set_body_pose(env, source, position, rotation)
            native_goal = predicate_holds(env, goal)
            if profile["require_native_goal"] and not native_goal:
                errors.append("Candidate does not satisfy the required native goal")
                continue
            if _has_bad_contact(env, source, owner):
                errors.append(
                    f"Candidate intersects scene at offset={offset}, lift={lift:.3f} m"
                )
                continue
            try:
                pose = set_robot_goal_pose(env, goal, grasp_template)
            except ValueError as error:
                errors.append(str(error))
                continue
            # Close to the first bilateral contact while retaining the measured
            # wrist orientation and object-relative grasp location.
            for width in np.linspace(0.04, 0.0, 81):
                env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = [
                    width,
                    -width,
                ]
                env.sim.forward()
                if env.env._check_grasp(robot.gripper, obj):
                    break
            else:
                errors.append("Demonstration grasp has no bilateral object contact")
                continue
            return {
                **pose,
                "construction_method": profile["kind"],
                "grasp_template_key": profile["grasp_template_key"],
                "position_offset_in_upright_target": list(offset),
                "object_yaw_degrees": float(yaw),
                "object_up_world": (
                    rotation
                    @ np.asarray(profile.get("standing_axis_in_object", [0, 0, 1]))
                ).tolist(),
                "gripper_width_qpos": float(width),
                "bilateral_grasp": True,
                "native_goal_in_visual_state": native_goal,
                "visual_stage": profile["visual_stage"],
                "clearance_above_region": clearance,
                "additional_lift_m": float(lift),
            }
    env.set_state(before)
    env.sim.forward()
    raise ValueError(f"No held insertion pose for {goal}: {errors[-1:]}")


def _geom_world_bounds(env: Any, geom_ids: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return collision-geometry bounds in world coordinates."""
    model, data = env.sim.model, env.sim.data
    bounds = []
    for geom_id in geom_ids:
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        box = model.geom_aabb[geom_id]
        center = data.geom_xpos[geom_id] + rotation @ box[:3]
        half_size = np.abs(rotation) @ box[3:]
        bounds.append((center - half_size, center + half_size))
    return np.min([b[0] for b in bounds], axis=0), np.max(
        [b[1] for b in bounds], axis=0
    )


def _find_placed_insertion(
    env: Any, goal: tuple[str, ...], profile: dict, pose_robot: bool = True
) -> dict:
    """Find a supported native In endpoint while leaving other objects fixed."""
    source, target = goal[1:]
    origin, frame = state_transform(env, target)
    upright = Rotation.from_euler("z", np.arctan2(frame[1, 0], frame[0, 0])).as_matrix()
    rotation = upright @ np.asarray(profile["object_rotation"])
    owner = env.env.object_states_dict[target].parent_name
    source_ids = {
        env.sim.model.geom_name2id(g) for g in env.env.get_object(source).contact_geoms
    }
    basket_ids = {
        env.sim.model.geom_name2id(g) for g in env.env.get_object(owner).contact_geoms
    }
    occupied = {}
    for name, obj in env.env.objects_dict.items():
        if name not in {source, owner} and predicate_holds(env, ("in", name, target)):
            occupied[name] = {env.sim.model.geom_name2id(g) for g in obj.contact_geoms}
    content_ids = set().union(*occupied.values()) if occupied else set()
    support_ids = basket_ids | content_ids
    robot = env.robots[0]
    robot_ids = {
        env.sim.model.geom_name2id(g)
        for g in robot.robot_model.contact_geoms + robot.gripper.contact_geoms
    }
    before = env.get_sim_state().copy()
    native_half_size = np.abs(
        frame @ np.asarray(env.env.object_sites_dict[target].size)
    )
    lower_z = origin[2] - native_half_size[2] - 0.009
    native_upper_z = origin[2] + native_half_size[2] - 1e-5
    offsets = [np.asarray(value, dtype=float) for value in profile["position_offsets"]]
    errors = []

    def contact_state() -> tuple[bool, set[int], float]:
        bad = False
        supporting = set()
        closest = float("inf")
        for contact in env.sim.data.contact[: env.sim.data.ncon]:
            if contact.geom1 in source_ids and contact.geom2 not in source_ids:
                other, upward = contact.geom2, -float(contact.frame[2])
            elif contact.geom2 in source_ids and contact.geom1 not in source_ids:
                other, upward = contact.geom1, float(contact.frame[2])
            else:
                continue
            if other in robot_ids:
                continue
            closest = min(closest, float(contact.dist))
            tolerance = -0.003 if other in basket_ids else -0.0005
            bad |= contact.dist < tolerance
            if (
                other in support_ids
                and upward > 0.5
                and -0.003 <= contact.dist <= 0.001
            ):
                supporting.add(other)
        return bool(bad), supporting, closest

    def at_height(position: np.ndarray, height: float) -> tuple[bool, set[int], float]:
        pose = position.copy()
        pose[2] = height
        _set_body_pose(env, source, pose, rotation)
        return contact_state()

    def supported_height(position: np.ndarray, upper_z: float) -> float | None:
        # Locate first contact from above rather than testing every millimetre.
        # A slight penetration keeps contact robust to floating-point rounding,
        # while remaining below the existing inter-object penetration tolerance.
        if at_height(position, upper_z)[2] < -0.0001:
            return None
        if at_height(position, lower_z)[2] >= -0.0001:
            return None
        lo, hi = lower_z, upper_z
        for _ in range(14):
            mid = (lo + hi) / 2
            if at_height(position, mid)[2] < -0.0001:
                lo = mid
            else:
                hi = mid
        at_height(position, hi)
        return hi

    try:
        base_position = origin + upright @ offsets[0]
        _set_body_pose(env, source, base_position, rotation)
        bottom, _ = _geom_world_bounds(env, source_ids)
        _, support_top = _geom_world_bounds(env, support_ids)
        clear_z = support_top[2] - (bottom[2] - base_position[2]) + 0.01
        upper_z = min(native_upper_z, clear_z)
        for offset in offsets:
            position = origin + upright @ offset
            if np.any(np.abs(position[:2] - origin[:2]) >= native_half_size[:2]):
                continue
            bad, supporting, _ = at_height(position, position[2])
            native = predicate_holds(env, goal)
            acceptable = not bad and bool(supporting)
            acceptable &= native
            if not acceptable:
                height = supported_height(position, upper_z)
                if height is None:
                    continue
                bad, supporting, _ = contact_state()
                native = predicate_holds(env, goal)
                if bad or not supporting:
                    continue
                if not native:
                    continue
            try:
                pose = (
                    set_robot_goal_pose(env, goal, profile["grasp_template"])
                    if pose_robot
                    else {}
                )
            except ValueError as error:
                errors.append(str(error))
                continue
            if pose_robot and env.env._check_grasp(
                robot.gripper, env.env.get_object(source)
            ):
                continue
            source_position, _ = state_transform(env, source)
            stacked_on = [name for name, ids in occupied.items() if supporting & ids]
            return {
                **pose,
                "construction_method": "placed_insertion",
                "placement_mode": "inside_basket",
                "native_goal_in_visual_state": bool(native),
                "supported_by_container": bool(supporting & basket_ids),
                "supported_by_existing_contents": stacked_on,
                "existing_contents_moved": False,
                "bilateral_grasp": False,
                "visual_stage": profile["visual_stage"],
                "position_offset_in_upright_target": offset.tolist(),
                "support_correction_m": float(source_position[2] - position[2]),
                "additional_lift_m": 0.0,
            }
        raise ValueError(
            f"No supported released basket endpoint for {goal}: {errors[-1:]}"
        )
    except Exception:
        env.set_state(before)
        env.sim.forward()
        raise


def _set_placed_insertion(env: Any, goal: tuple[str, ...], profile: dict) -> dict:
    """Render a native basket endpoint, optionally repacking its completed item.

    Repacking changes only the reference state inside preserve_simulation. Both
    items remain contained, supported and nonintersecting; the rollout state and
    its ordered success predicate are never modified.
    """
    before = env.get_sim_state().copy()
    try:
        return _find_placed_insertion(env, goal, profile)
    except ValueError as original_error:
        if not profile.get("allow_repack_existing_contents", False):
            raise
        original_message = str(original_error)
    source, target = goal[1:]
    completed = [
        name
        for name in profile.get("repack_sources", ())
        if name != source and predicate_holds(env, ("in", name, target))
    ]
    if len(completed) != 1:
        raise ValueError(original_message)
    placed = completed[0]
    origin, frame = state_transform(env, target)
    upright = Rotation.from_euler("z", np.arctan2(frame[1, 0], frame[0, 0])).as_matrix()
    old_position, old_rotation = state_transform(env, placed)
    old_offset = upright.T @ (old_position - origin)
    half_size = np.asarray(env.env.object_sites_dict[target].size)
    side = 0.65 * half_size[:2]
    offsets = [
        np.array([x * side[0], y * side[1], old_offset[2]])
        for x, y in [
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]
    ]
    offsets.sort(key=lambda value: float(np.linalg.norm(value[:2] - old_offset[:2])))
    errors = []
    try:
        for offset in offsets:
            env.set_state(before)
            env.sim.forward()
            placed_profile = {
                "object_rotation": (upright.T @ old_rotation).tolist(),
                "position_offsets": [offset.tolist()],
                "visual_stage": profile["visual_stage"],
            }
            try:
                _find_placed_insertion(
                    env, ("in", placed, target), placed_profile, pose_robot=False
                )
                source_profile = dict(profile)
                z = profile["position_offsets"][0][2]
                source_profile["position_offsets"] = [
                    [-offset[0], -offset[1], z],
                    [-offset[0], 0.0, z],
                    [0.0, -offset[1], z],
                    *profile["position_offsets"],
                ]
                result = _find_placed_insertion(env, goal, source_profile)
                owner = env.env.object_states_dict[target].parent_name
                if not predicate_holds(env, ("in", placed, target)) or _has_bad_contact(
                    env, placed, owner
                ):
                    raise ValueError(
                        "Joint endpoint invalidated the completed placement"
                    )
                position, rotation = state_transform(env, placed)
                if not np.allclose(rotation, old_rotation, atol=1e-8):
                    raise ValueError(
                        "Repacking must retain the completed object's orientation"
                    )
                return {
                    **result,
                    "placement_mode": "repack_completed_item",
                    "existing_contents_moved": True,
                    "repacked_goal_objects": [
                        {
                            "object": placed,
                            "position_before": old_position.tolist(),
                            "position_in_goal": position.tolist(),
                            "orientation_changed": False,
                        }
                    ],
                }
            except ValueError as error:
                errors.append(str(error))
        raise ValueError(
            f"No supported joint basket endpoint for {goal}: {errors[-1:]}"
        )
    except Exception:
        env.set_state(before)
        env.sim.forward()
        raise


def render_insertion_goal(
    env: Any, goal: tuple[str, ...], profile: dict
) -> tuple[np.ndarray, dict]:
    """Render a held waypoint or released endpoint and restore simulator inputs."""
    height, width = env.env._get_observations()["agentview_image"].shape[:2]
    with preserve_simulation(env):
        metadata = (
            _set_placed_insertion(env, goal, profile)
            if profile["kind"] == "placed_insertion"
            else _set_held_insertion(env, goal, profile)
        )
        return render_goal_state(env, height, width), metadata
