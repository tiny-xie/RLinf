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

"""Scene-derived subgoal images for standard LIBERO and classic LIBERO-Pro."""

from __future__ import annotations

import json
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import mujoco
import numpy as np
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from scipy.spatial.transform import Rotation

from rlinf.envs.sim.libero.utils import get_libero_type
from rlinf.utils.logging import get_logger

if get_libero_type() == "pro":
    from liberopro.liberopro.envs.bddl_utils import robosuite_parse_problem
    from liberopro.liberopro.envs.predicates import eval_predicate_fn
else:
    from libero.libero.envs.bddl_utils import robosuite_parse_problem
    from libero.libero.envs.predicates import eval_predicate_fn


def predicate_key(predicate: tuple | list) -> str:
    """Return the stable key used in the demonstration pose library."""
    return "|".join(str(value).lower() for value in predicate)


def plan_pro_goals(
    native_goals: list,
    goal_order: list | None = None,
    pick_objects: list[str] | None = None,
) -> list[tuple[str, ...]]:
    """Order endpoints and add opening prerequisites for articulated containers.

    An explicit order must be a permutation of the native goals. Articulation
    prerequisites and close-last ordering still apply; native rewards are intact.
    Selected placement objects receive an additional pick-and-lift stage.
    """
    goals = [tuple(str(x).lower() for x in goal) for goal in native_goals]
    for goal in goals:
        arity = {"on": 3, "in": 3, "open": 2, "close": 2, "turnon": 2, "turnoff": 2}
        if not goal or len(goal) != arity.get(goal[0]):
            raise ValueError(f"Unsupported PRO goal: {goal}")
    if not goals or len(set(goals)) != len(goals):
        raise ValueError("PRO goals must be nonempty and unique.")
    pick_objects = set(pick_objects or [])
    placement_objects = {goal[1] for goal in goals if goal[0] in {"on", "in"}}
    if not pick_objects <= placement_objects:
        raise ValueError("Pick subgoals must refer to native placement objects.")
    if goal_order is not None:
        requested = [tuple(str(x).lower() for x in goal) for goal in goal_order]
        if len(requested) != len(goals) or set(requested) != set(goals):
            raise ValueError("goal_order must contain every native goal exactly once.")
        goals = requested
    stages = []
    ordered = sorted(
        goals,
        key=lambda g: {
            "open": 0,
            "turnon": 1,
            "turnoff": 1,
            "on": 2,
            "in": 2,
            "close": 3,
        }[g[0]],
    )
    for goal in ordered:
        if goal[0] == "in":
            target = goal[2]
            opening = None
            if "_cabinet_" in target and target.endswith("_region"):
                opening = ("open", target)
            elif target.startswith("microwave_"):
                opening = ("open", "_".join(target.split("_")[:2]))
            if opening and opening not in stages:
                stages.append(opening)
        if goal not in stages:
            if goal[0] in {"on", "in"} and goal[1] in pick_objects:
                stages.append(("pick", goal[1]))
            stages.append(goal)
    return stages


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


@lru_cache(maxsize=1)
def _pose_libraries(cap_path: str) -> dict:
    """Keep only the pose libraries in each worker, not the suite manifests."""
    return json.loads(Path(cap_path).read_text())["pose_libraries"]


@lru_cache(maxsize=8)
def load_pro_templates(cap_path: str, pose_library: str) -> dict:
    """Load templates extracted from successful training demonstration endpoints."""
    library = _pose_libraries(cap_path)[pose_library]
    if library.get("version") != 1:
        raise ValueError("Unsupported PRO goal pose library version.")
    templates = library["templates"].copy()
    for key, profile in library.get("visual_goal_overrides", {}).items():
        if profile["kind"] not in {
            "held_cup_insertion",
            "held_insertion",
            "held_placement",
            "contact_operation",
        }:
            raise ValueError(f"Unsupported visual goal profile: {profile['kind']}")
        templates[key] = {
            **templates[key],
            "visual_goal": {
                **profile,
                "grasp_template": deepcopy(templates[profile["grasp_template_key"]]),
            },
        }
    return templates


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


def set_articulation_goal(env: Any, goal: tuple[str, ...]) -> None:
    """Set an articulation endpoint and carry objects inside a moving drawer."""
    kind, target = goal
    rob = env.env
    state = rob.object_states_dict[target]
    owner = getattr(state, "parent_name", target)
    obj = rob.get_object(owner)
    if state.object_state_type == "site":
        joints = rob.object_sites_dict[target].joints
    else:
        joints = obj.joints
    joints = [
        j
        for j in joints
        if isinstance(env.sim.model.get_joint_qpos_addr(j), (int, np.integer))
    ]
    if not joints:
        raise ValueError(f"No scalar articulation joint for {target}")
    bounds = obj.object_properties["articulation"][f"default_{kind}_ranges"]
    if not bounds:
        raise ValueError(f"No articulation range for {goal}")

    carried = {}
    for region, region_state in rob.object_states_dict.items():
        if (
            region_state.object_state_type != "site"
            or getattr(region_state, "parent_name", None) != owner
        ):
            continue
        if state.object_state_type == "site" and region != target:
            continue
        origin, frame = state_transform(env, region)
        for name, other in rob.object_states_dict.items():
            if other.object_state_type != "object" or other.is_fixture or name == owner:
                continue
            if predicate_holds(env, ("in", name, region)):
                try:
                    _free_joint_address(env, name)
                except ValueError:
                    continue
                pos, rot = state_transform(env, name)
                carried[name] = (region, frame.T @ (pos - origin), frame.T @ rot)

    for value in (float(np.mean(bounds)), *map(float, bounds)):
        for joint in joints:
            joint_id = env.sim.model.joint_name2id(joint)
            limits = env.sim.model.jnt_range[joint_id]
            q = (
                np.clip(value, *limits)
                if env.sim.model.jnt_limited[joint_id]
                else value
            )
            env.sim.data.set_joint_qpos(joint, q)
        env.sim.forward()
        if predicate_holds(env, goal):
            break
    else:
        raise ValueError(f"Could not satisfy articulation goal: {goal}")
    for name, (region, local_pos, local_rot) in carried.items():
        origin, frame = state_transform(env, region)
        _set_body_pose(env, name, origin + frame @ local_pos, frame @ local_rot)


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


def set_placement_goal(env: Any, goal: tuple[str, ...], template: dict) -> None:
    """Place an object in a native goal region without overlapping other objects."""
    kind, source, target = goal
    state = env.env.object_states_dict[target]
    owner = getattr(state, "parent_name", target)
    origin, frame = state_transform(env, target)
    relative_rotation = np.asarray(template["object_rotation_in_target"])
    rotation = frame @ relative_rotation
    preferred = np.asarray(template["object_position_in_target"])
    candidates = [origin + frame @ preferred]
    if state.object_state_type == "site":
        size = np.asarray(env.env.object_sites_dict[target].size)
        xy = [(0.0, 0.0)] + [
            (x, y)
            for x in (-0.9, 0.9, -0.7, 0.7, -0.5, 0.5, -0.25, 0.25)
            for y in (-0.9, 0.9, -0.7, 0.7, -0.5, 0.5, 0.0)
        ]
        all_goals = robosuite_parse_problem(env.env.bddl_file_name)["goal_state"]
        cooccupants = [
            g[1]
            for g in all_goals
            if len(g) == 3 and g[0].lower() == kind and g[2] == target
        ]
        if len(cooccupants) == 2:
            side = 1 if cooccupants.index(source) == 0 else -1
            xy.insert(0, (side * 0.7, side * 0.7))
            candidates = [
                origin
                + frame
                @ np.array(
                    [side * 0.7 * size[0], side * 0.7 * size[1], preferred[2] + dz]
                )
                for dz in np.linspace(0.004, -0.004, 17)
            ] + candidates
        # The demo height is usually already supported. Search around it before
        # exploring the region's vertical extent.
        z_values = np.r_[
            preferred[2] + np.linspace(0.012, -0.012, 25),
            np.linspace(size[2] + 0.1, -size[2] - 0.01, 90),
        ]
        for x, y in xy:
            candidates.extend(
                origin + frame @ np.array([x * size[0], y * size[1], z])
                for z in z_values
            )
    else:
        candidates.extend(
            origin + frame @ np.array([0, 0, z]) for z in np.linspace(0.25, -0.03, 281)
        )
    rotations = [rotation]
    if kind == "in":
        rotations += [
            rotation @ Rotation.from_euler(axis, angle).as_matrix()
            for axis in ("x", "y")
            for angle in (-np.pi / 2, np.pi / 2)
        ]
    for candidate_rotation in rotations:
        for position in candidates:
            _set_body_pose(env, source, np.asarray(position), candidate_rotation)
            if predicate_holds(env, goal) and not _has_bad_contact(env, source, owner):
                return
    raise ValueError(f"Could not render a nonoverlapping placement target: {goal}")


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


def _set_demo_goal_state(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Retarget the demonstration endpoint to the current scene."""
    if goal[0] in {"on", "in"}:
        set_placement_goal(env, goal, template)
    else:
        set_articulation_goal(env, goal)
    if goal[0] in {"on", "in"}:
        # Placement predicates do not constrain yaw. A copied demo yaw may
        # require an unreachable wrist orientation at a perturbed location.
        source_position, source_rotation = state_transform(env, goal[1])
        owner = getattr(env.env.object_states_dict[goal[2]], "parent_name", goal[2])
        last_error = None
        for yaw in (0, np.pi / 2, -np.pi / 2, np.pi):
            _set_body_pose(
                env,
                goal[1],
                source_position,
                Rotation.from_euler("z", yaw).as_matrix() @ source_rotation,
            )
            if not predicate_holds(env, goal) or _has_bad_contact(env, goal[1], owner):
                continue
            try:
                pose_info = set_robot_goal_pose(env, goal, template)
                pose_info["object_yaw_adjustment"] = float(yaw)
                break
            except ValueError as error:
                last_error = error
        else:
            raise ValueError(f"No reachable robot endpoint for {goal}: {last_error}")
    else:
        pose_info = set_robot_goal_pose(env, goal, template)
    if not predicate_holds(env, goal):
        raise ValueError(f"Robot retargeting invalidated goal: {goal}")
    return pose_info


def set_pro_goal_state(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Find a supported object placement and a reachable demo-relative arm pose."""
    before = env.get_sim_state().copy()
    try:
        info = _set_demo_goal_state(env, goal, template)
        return {**info, "construction_method": "demo_endpoint"}
    except ValueError as error:
        if goal[0] not in {"on", "in"}:
            raise
        original_error = str(error)
        env.set_state(before)
        env.sim.forward()

    kind, source, target = goal
    target_state = env.env.object_states_dict[target]
    owner = getattr(target_state, "parent_name", target)
    origin, frame = state_transform(env, target)
    preferred = np.asarray(template["object_position_in_target"])
    base_rotation = frame @ np.asarray(template["object_rotation_in_target"])
    if target_state.object_state_type == "site":
        size = np.asarray(env.env.object_sites_dict[target].size)
        extent = size[:2]
        low, high = -size[2] - 0.01, size[2] + 0.1
    else:
        target_object = env.env.get_object(target)
        radius = float(target_object.horizontal_radius)
        extent = np.array([radius, radius])
        low, high = -0.03, 0.25
    fractions = [(0.0, 0.0)]
    for radius in (0.3, 0.55, 0.8):
        fractions.extend(
            (radius * x, radius * y)
            for x, y in (
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            )
        )
    # Supported contact may occupy a very narrow vertical interval. Search in
    # millimetres, and only invoke IK once for each supported XY/orientation.
    heights = np.unique(np.r_[preferred[2], np.arange(low, high + 0.0005, 0.001)])
    heights = sorted(heights, key=lambda z: abs(z - preferred[2]))
    orientations = [base_rotation]
    if kind == "in":
        orientations += [
            base_rotation @ Rotation.from_euler(axis, angle).as_matrix()
            for axis in ("x", "y")
            for angle in (-np.pi / 2, np.pi / 2)
        ]
    failures, checked = [], 0
    arm_indexes = env.robots[0]._ref_joint_pos_indexes
    original_arm = env.sim.data.qpos[arm_indexes].copy()
    dense_fractions = [
        (x, y)
        for x in (-0.95, -0.8, -0.55, -0.3, 0.0, 0.3, 0.55, 0.8, 0.95)
        for y in (0.0, -0.3, 0.3, -0.55, 0.55, -0.8, 0.8, -0.95, 0.95)
    ]
    searches = (
        ("coarse", fractions, (0, np.pi / 2, -np.pi / 2, np.pi)),
        ("dense", dense_fractions, np.deg2rad(np.arange(-180, 180, 22.5))),
    )
    visited = set()
    for resolution, candidate_fractions, yaws in searches:
        for x, y in candidate_fractions:
            for orientation_index, rotation in enumerate(orientations):
                for yaw in yaws:
                    candidate_key = (
                        x,
                        y,
                        orientation_index,
                        round(float(yaw) % (2 * np.pi), 10),
                    )
                    if candidate_key in visited:
                        continue
                    visited.add(candidate_key)
                    candidate_rotation = (
                        Rotation.from_euler("z", yaw).as_matrix() @ rotation
                    )
                    for z in heights:
                        local = np.array([x * extent[0], y * extent[1], z])
                        _set_body_pose(
                            env, source, origin + frame @ local, candidate_rotation
                        )
                        if not predicate_holds(env, goal) or _has_bad_contact(
                            env, source, owner
                        ):
                            continue
                        checked += 1
                        env.sim.data.qpos[arm_indexes] = original_arm
                        env.sim.forward()
                        try:
                            info = set_robot_goal_pose(env, goal, template)
                        except ValueError as error:
                            failures.append(str(error))
                            break
                        if predicate_holds(env, goal) and not _has_bad_contact(
                            env, source, owner
                        ):
                            return {
                                **info,
                                "construction_method": "joint_placement_ik_search",
                                "placement_search": resolution,
                                "initial_error": original_error,
                                "object_position_in_target": local.tolist(),
                                "object_yaw_adjustment": float(yaw),
                                "supported_candidates_checked": checked,
                            }
                        break
    env.set_state(before)
    env.sim.forward()
    raise ValueError(
        f"No supported reachable endpoint for {goal}; tested {checked} placements. "
        f"Initial error: {original_error}. Last IK error: {failures[-1:]}."
    )


def render_pro_goal_state(env: Any, height: int, width: int) -> np.ndarray:
    """Render the current endpoint without changing observation sampling clocks."""
    env._post_process()
    convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    image = env.sim.render(
        camera_name="agentview", height=height, width=width, depth=False
    )
    return image[::convention].copy()


@contextmanager
def preserve_pro_simulation(env: Any) -> Iterator[None]:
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
    Pre-release previews change only the rendered
    image, not stage completion or the benchmark reward.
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
    for offset in profile["position_offsets"]:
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
            _set_body_pose(env, source, position, rotation)
            native_goal = predicate_holds(env, goal)
            if (profile["require_native_goal"] and not native_goal) or _has_bad_contact(
                env, source, owner
            ):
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
                "object_up_world": rotation[:, 2].tolist(),
                "gripper_width_qpos": float(width),
                "bilateral_grasp": True,
                "native_goal_in_visual_state": native_goal,
                "visual_stage": profile["visual_stage"],
                "clearance_above_region": clearance,
            }
    env.set_state(before)
    env.sim.forward()
    raise ValueError(f"No held insertion pose for {goal}: {errors[-1:]}")


def _set_pick_goal(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Show the selected object held above its live position, without reorienting it."""
    source = goal[1]
    position, rotation = state_transform(env, source)
    position[2] += template["pick_lift_height"]
    _set_body_pose(env, source, position, rotation)
    robot = env.robots[0]
    grasp = deepcopy(template)
    grasp["arm_qpos"] = env.sim.data.qpos[robot._ref_joint_pos_indexes].tolist()
    obj = env.env.get_object(source)
    errors = []
    # Circular plate rims allow equivalent grasp locations without rotating the
    # plate itself. Recorded object grasps retain their single demonstrated pose.
    for yaw in template.get("pick_grasp_yaw_degrees", [0]):
        candidate = deepcopy(grasp)
        axes = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        candidate["eef_position_in_reference"] = (
            axes @ np.asarray(grasp["eef_position_in_reference"])
        ).tolist()
        candidate["eef_rotation_in_reference"] = (
            axes @ np.asarray(grasp["eef_rotation_in_reference"])
        ).tolist()
        try:
            pose_info = set_robot_goal_pose(env, goal, candidate)
        except ValueError as error:
            errors.append(str(error))
            continue
        for width in np.linspace(0.04, 0.0, 81):
            env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = [width, -width]
            env.sim.forward()
            if env.env._check_grasp(robot.gripper, obj):
                return {
                    **pose_info,
                    "construction_method": "pick_lift",
                    "object": source,
                    "lift_height": template["pick_lift_height"],
                    "bilateral_grasp": True,
                    "gripper_width_qpos": float(width),
                    "grasp_yaw_degrees": float(yaw),
                }
        errors.append(f"No bilateral contact at grasp yaw {yaw}")
    raise ValueError(f"No bilateral grasp for pick subgoal: {source}; {errors[-1:]}")


def _set_held_placement(
    env: Any, goal: tuple[str, ...], template: dict, *, above_plate: bool = False
) -> dict:
    """Show a demonstrated grasp at or above a valid placement endpoint."""
    profile = template["visual_goal"]
    source, target = goal[1:]
    placement = deepcopy(template)
    if profile.get("object_rotation_reference") == "current":
        _, axes = state_transform(env, target)
        _, rotation = state_transform(env, source)
        placement["object_rotation_in_target"] = (axes.T @ rotation).tolist()
    if above_plate:
        position, rotation = state_transform(env, target)
        position[2] += float(template["object_position_in_target"][2])
    else:
        set_placement_goal(env, goal, placement)
        position, rotation = state_transform(env, source)
    robot = env.robots[0]
    obj = env.env.get_object(source)
    owner = getattr(env.env.object_states_dict[target], "parent_name", target)
    errors = []
    for lift in profile.get("lift_heights", [0.035, 0.025]):
        for yaw in profile.get("yaw_degrees", [0, 90, -90, 180]):
            candidate_rotation = (
                Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ rotation
            )
            _set_body_pose(
                env, source, position + np.array([0, 0, lift]), candidate_rotation
            )
            if _has_bad_contact(env, source, owner):
                continue
            try:
                pose = set_robot_goal_pose(env, goal, profile["grasp_template"])
            except ValueError as error:
                errors.append(str(error))
                continue
            for width in np.linspace(0.04, 0, 81):
                env.sim.data.qpos[robot._ref_gripper_joint_pos_indexes] = [
                    width,
                    -width,
                ]
                env.sim.forward()
                if env.env._check_grasp(robot.gripper, obj):
                    native_goal = predicate_holds(env, goal)
                    if profile.get("require_native_goal", False) and not native_goal:
                        break
                    target_contact = None
                    if profile.get("require_target_contact", False):
                        target_contact = bool(
                            env.env.check_contact(obj, env.env.get_object(owner))
                        )
                        if not target_contact:
                            break
                    return {
                        **pose,
                        "construction_method": "held_placement",
                        "grasp_template_key": profile["grasp_template_key"],
                        "bilateral_grasp": True,
                        "lift_above_native_endpoint": float(lift),
                        "object_yaw_degrees": float(yaw),
                        "gripper_width_qpos": float(width),
                        "visual_stage": profile["visual_stage"],
                        "native_goal_in_visual_state": native_goal,
                        "target_contact": target_contact,
                    }
            errors.append("No bilateral contact at the demonstrated grasp")
    raise ValueError(f"No held placement preview for {goal}: {errors[-1:]}")


def _set_contact_operation(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Show the hand touching the operated object at its native endpoint."""
    profile = template["visual_goal"]
    contact_template = {**template, **profile["grasp_template"]}
    # Placement geometry belongs to this task; only the hand pose is transferred.
    for key in ("object_position_in_target", "object_rotation_in_target"):
        if key in template:
            contact_template[key] = template[key]
    if len(goal) == 3 and profile.get("object_rotation_reference") == "current":
        _, axes = state_transform(env, goal[2])
        _, rotation = state_transform(env, goal[1])
        contact_template["object_rotation_in_target"] = (axes.T @ rotation).tolist()
    pose = set_pro_goal_state(env, goal, contact_template)
    state = env.env.object_states_dict[goal[1]]
    owner = getattr(state, "parent_name", goal[1])
    object_ids = {
        env.sim.model.geom_name2id(x) for x in env.env.get_object(owner).contact_geoms
    }
    robot = env.robots[0]
    finger_ids = {env.sim.model.geom_name2id(x) for x in robot.gripper.contact_geoms}
    _, reference_rotation = state_transform(env, goal[1])
    correction = np.zeros(3)
    for _ in range(6):
        contacts = [
            c
            for c in env.sim.data.contact[: env.sim.data.ncon]
            if ({c.geom1, c.geom2} & object_ids) and ({c.geom1, c.geom2} & finger_ids)
        ]
        if contacts:
            if min(c.dist for c in contacts) < -0.004:
                raise ValueError(f"Deep hand penetration in operation preview: {goal}")
            return {
                **pose,
                "construction_method": "contact_operation",
                "gripper_contacts": len(contacts),
                "visual_stage": profile["visual_stage"],
                "contact_correction": correction.tolist(),
            }
        nearest = None
        for finger_id in finger_ids:
            for object_id in object_ids:
                points = np.zeros(6)
                distance = mujoco.mj_geomDistance(
                    env.sim.model._model,
                    env.sim.data._data,
                    finger_id,
                    object_id,
                    0.04,
                    points,
                )
                if 0 < distance < 0.04 and (nearest is None or distance < nearest[0]):
                    direction = points[3:] - points[:3]
                    centers = (
                        env.sim.data.geom_xpos[object_id]
                        - env.sim.data.geom_xpos[finger_id]
                    )
                    if direction @ centers < 0:
                        direction = -direction
                    nearest = (distance, direction)
        if nearest is None:
            break
        correction += reference_rotation.T @ (nearest[1] * (1 + 0.001 / nearest[0]))
        if np.linalg.norm(correction) > 0.035:
            break
        adjusted = deepcopy(contact_template)
        adjusted["eef_position_in_reference"] = (
            np.asarray(contact_template["eef_position_in_reference"]) + correction
        ).tolist()
        pose = set_robot_goal_pose(env, goal, adjusted)
    raise ValueError(f"No hand contact in operation preview: {goal}")


def render_pro_goal(
    env: Any, goal: tuple[str, ...], template: dict
) -> tuple[np.ndarray, dict]:
    """Render a reachable endpoint from the live scene without advancing it."""
    height, width = env.env._get_observations()["agentview_image"].shape[:2]
    with preserve_pro_simulation(env):
        profile = template.get("visual_goal")
        scope = profile.get("bddl_parent_names", []) if profile else []
        if goal[0] == "pick":
            pose_info = _set_pick_goal(env, goal, template)
        elif profile and (
            not scope or Path(env.env.bddl_file_name).parent.name in scope
        ):
            if profile["kind"] == "held_placement":
                pose_info = _set_held_placement(env, goal, template)
            elif profile["kind"] == "contact_operation":
                pose_info = _set_contact_operation(env, goal, template)
            else:
                pose_info = _set_held_insertion(env, goal, profile)
        else:
            pose_info = set_pro_goal_state(env, goal, template)
        return render_pro_goal_state(env, height, width), pose_info


def refine_pro_goal_state(env: Any, goal: tuple[str, ...], template: dict) -> dict:
    """Retry failed previews only. The caller restores simulator state."""
    retry = deepcopy(template)
    source = goal[1]
    if goal[0] == "pick":
        if np.linalg.norm(state_transform(env, source)[0][:2]) > 0.8:
            raise ValueError("Object is outside the tabletop workspace")
        if not source.startswith("akita_black_bowl_"):
            raise ValueError("No alternative grasp for this object")
        # A bowl rim admits alternative grasp azimuths without moving the bowl.
        retry["pick_grasp_yaw_degrees"] = [180, 90, -90, 45, -45, 135, -135]
        return {**_set_pick_goal(env, goal, retry), "retry": "bowl_rim"}
    profile = retry.get("visual_goal", {})
    if goal[0] == "in" and profile.get("kind") in {
        "held_insertion",
        "held_cup_insertion",
    }:
        # Do not compose an insertion tilt with an already tipped live object.
        profile["object_rotation_reference"] = "target"
        offsets = profile["position_offsets"]
        if "microwave" in goal[2]:
            profile["yaw_degrees"] = [0, 15, -15, 30, -30, 90, -90, 180]
            profile["position_offsets"] = offsets + [
                [x, y, z]
                for z in (-0.01, 0.0, -0.025)
                for y in (-0.065, -0.045, -0.025)
                for x in (0.0, 0.02, -0.02)
            ]
        elif "basket" in goal[2]:
            profile["yaw_degrees"] = [0, 90, -90, 180]
            profile["position_offsets"] = offsets + [
                [x, y, 0] for x in (0, -0.035, 0.035) for y in (0, 0.035, -0.035)
            ]
        else:
            raise ValueError("No insertion retry for this target")
        return {**_set_held_insertion(env, goal, profile), "retry": "target_frame"}
    if (
        goal[0] == "on"
        and goal[2].startswith("plate_")
        and profile.get("kind") == "held_placement"
    ):
        profile["object_rotation_reference"] = "target"
        profile["yaw_degrees"] = [0, 90, -90, 180, 45, -45, 135, -135]
        retry["object_rotation_in_target"] = np.eye(3).tolist()
        try:
            return {**_set_held_placement(env, goal, retry), "retry": "upright_plate"}
        except ValueError:
            if not source.startswith("akita_black_bowl_"):
                raise
        # Search inside the native 3 cm horizontal bound. Keep actual plate
        # contact, collision checks and the demonstrated bilateral grasp.
        origin, frame = state_transform(env, goal[2])
        z0 = retry["object_position_in_target"][2]
        for radius in (0.012, 0.023, 0.029):
            for angle in np.arange(0.0, 2 * np.pi, np.pi / 6):
                for dz in (
                    0,
                    -0.001,
                    0.001,
                    -0.002,
                    0.002,
                    0.003,
                    0.004,
                    0.005,
                    0.006,
                    0.008,
                    0.01,
                ):
                    offset = np.array(
                        [radius * np.cos(angle), radius * np.sin(angle), z0 + dz]
                    )
                    _set_body_pose(env, source, origin + frame @ offset, frame)
                    if not predicate_holds(env, goal) or _has_bad_contact(
                        env, source, goal[2]
                    ):
                        continue
                    retry["object_position_in_target"] = offset.tolist()
                    try:
                        return {
                            **_set_held_placement(env, goal, retry),
                            "retry": "plate_offset",
                        }
                    except ValueError:
                        break
        # An occupied plate may have no collision-free contact pose. Show the
        # held bowl immediately above it without moving any distractor.
        profile.update(
            require_native_goal=False,
            require_target_contact=False,
            lift_heights=[0.015, 0.03, 0.05, 0.07, 0.09, 0.12, 0.15],
            visual_stage="pre_release_above_occupied_plate",
        )
        return {
            **_set_held_placement(env, goal, retry, above_plate=True),
            "retry": "blocked_plate_pre_release",
        }
    raise ValueError("No compatible retry for this preview")


def resolve_stage_prompts(stages, prompts: dict[str, str]) -> list[str]:
    """Accept either shared PnP instructions or a complete per-stage mapping."""
    expected = {predicate_key(g) for g in stages if g[0] != "pick"}
    separate = any(k.startswith("pick|") for k in prompts)
    if separate:
        expected.update(predicate_key(g) for g in stages if g[0] == "pick")
    if set(prompts) != expected:
        raise ValueError(f"Unexpected CaP prompt keys: {set(prompts) ^ expected}")
    result = []
    for i, stage in enumerate(stages):
        if stage[0] == "pick":
            target = stages[i + 1]
            if target[0] not in ("in", "on") or stage[1] != target[1]:
                raise ValueError(f"Unpaired pick stage: {stage}")
            if not separate:
                stage = target
        text = prompts[predicate_key(stage)]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty CaP prompt for {stage}")
        result.append(text)
    return result


class ProGoalSequenceEnv:
    """Expose staged visual goals while retaining the native full-task reward."""

    def __init__(
        self,
        env: Any,
        cap_path: str,
        pose_library: str,
        max_steps_per_subgoal: int = 520,
        completion_hold_steps: int = 3,
        failure_dump_dir: str | None = None,
        goal_renderer: str = "pro",
        goal_order: list | None = None,
        pick_subgoals: dict[str, dict] | None = None,
        stage_prompts: dict[str, str] | None = None,
        retry_failed_goals: bool = False,
    ):
        self.env = env
        self.failure_dump_dir = failure_dump_dir
        if goal_renderer not in {"pro", "b12_terminal"}:
            raise ValueError(f"Unsupported PRO goal renderer: {goal_renderer}")
        self.goal_renderer = goal_renderer
        self.native_goals = [
            tuple(x)
            for x in robosuite_parse_problem(env.env.bddl_file_name)["goal_state"]
        ]
        self.pick_subgoals = deepcopy(pick_subgoals or {})
        for source, settings in self.pick_subgoals.items():
            lift = float(settings.get("lift_height", 0.08))
            if lift <= 0 or not np.isfinite(lift):
                raise ValueError(f"Invalid pick goal lift height for {source}.")
            settings["lift_height"] = lift
        self.stages = plan_pro_goals(
            self.native_goals, goal_order, list(self.pick_subgoals)
        )
        self.retry_failed_goals = retry_failed_goals
        self._stage_prompts = (
            resolve_stage_prompts(self.stages, stage_prompts)
            if stage_prompts is not None
            else None
        )
        if self.goal_renderer == "b12_terminal":
            from rlinf.envs.sim.libero.atomic_eval import select_goal_robot_poses

            placement_stages = [g for g in self.stages if g[0] != "pick"]
            if any(goal[0] != "on" for goal in placement_stages):
                raise ValueError("The B12 terminal renderer supports On goals only.")
            poses = select_goal_robot_poses(
                _pose_libraries(cap_path)[pose_library], placement_stages
            )
            self.templates = {
                predicate_key(goal): {"joint_positions": pose}
                for goal, pose in zip(placement_stages, poses, strict=True)
            }
        else:
            self.templates = load_pro_templates(cap_path, pose_library)
        if self.pick_subgoals:
            self.templates = deepcopy(self.templates)
            for source, settings in self.pick_subgoals.items():
                pick_templates = load_pro_templates(cap_path, settings["pose_library"])
                grasp = deepcopy(pick_templates[settings["grasp_template_key"]])
                grasp.pop("visual_goal", None)
                grasp["pick_lift_height"] = settings["lift_height"]
                self.templates[predicate_key(("pick", source))] = grasp
        for goal in self.stages:
            if predicate_key(goal) not in self.templates:
                raise ValueError(f"Missing PRO demonstration template: {goal}")
        if max_steps_per_subgoal < 1 or completion_hold_steps < 1:
            raise ValueError("PRO stage budgets and completion hold must be positive.")
        self.max_steps_per_subgoal = max_steps_per_subgoal
        self.completion_hold_steps = completion_hold_steps
        self._active = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self) -> Any:
        self._active = False
        return self.env.reset()

    def _released(self, goal: tuple[str, ...]) -> bool:
        if goal[0] not in {"on", "in"}:
            return True
        return not self.env.env._check_grasp(
            self.env.robots[0].gripper, self.env.env.get_object(goal[1])
        )

    def _stage_complete(self, goal: tuple[str, ...]) -> bool:
        if goal[0] == "pick":
            source = goal[1]
            return bool(
                self.env.env._check_grasp(
                    self.env.robots[0].gripper, self.env.env.get_object(source)
                )
            )
        return predicate_holds(self.env, goal) and self._released(goal)

    def _select_goal(self) -> None:
        while self._stage < len(self.stages) and self._stage_complete(
            self.stages[self._stage]
        ):
            self._stage += 1
        if self._stage == len(self.stages):
            self._stage -= 1
            self._finished = True
            self._goal_image = self._last_obs["agentview_image"].copy()
            return
        goal = self.stages[self._stage]
        try:
            template = self.templates[predicate_key(goal)]
            if self.goal_renderer == "b12_terminal" and goal[0] != "pick":
                from rlinf.envs.sim.libero.atomic_eval import render_subgoal_images

                # Keep the same PRO stage controller while varying only the
                # goal-image construction used by the original B12 evaluation.
                with preserve_pro_simulation(self.env):
                    self._goal_image = render_subgoal_images(
                        self.env, [goal], [template["joint_positions"]]
                    )[0]
                self.pose_info = {"construction_method": "b12_terminal"}
            else:
                try:
                    self._goal_image, self.pose_info = render_pro_goal(
                        self.env, goal, template
                    )
                except ValueError as first_error:
                    if not self.retry_failed_goals:
                        raise
                    try:
                        with preserve_pro_simulation(self.env):
                            self.pose_info = refine_pro_goal_state(
                                self.env, goal, template
                            )
                            height, width = self._last_obs["agentview_image"].shape[:2]
                            self._goal_image = render_pro_goal_state(
                                self.env, height, width
                            )
                    except ValueError as retry_error:
                        raise ValueError(
                            f"{first_error}; retry: {retry_error}"
                        ) from retry_error
                    get_logger().info(
                        "Recovered CaP preview %s via %s", goal, self.pose_info["retry"]
                    )
        except ValueError as error:
            self._goal_generation_error = str(error)
            if self.failure_dump_dir is not None:
                try:
                    self._goal_failure_path = str(self._save_goal_failure(goal, error))
                except OSError:
                    get_logger().warning(
                        "Could not save the failed PRO goal state", exc_info=True
                    )
            # Keep the restored live scene frozen until LiberoEnv truncates this
            # trial. The placeholder image is never used to execute more actions.
            self._finished = True
            self._goal_image = self._last_obs["agentview_image"].copy()
            get_logger().error(
                "PRO goal generation failed; truncating this trial: %s. Scene: %s",
                error,
                self._goal_failure_path,
            )

    def _save_goal_failure(self, goal: tuple[str, ...], error: ValueError) -> Path:
        """Save the restored live scene so an intermediate failure can be replayed."""
        directory = Path(self.failure_dump_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"goal_failure_{uuid4().hex}.npz"
        sim = self.env.sim
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(sim.model._model, spec))
        mujoco.mj_getState(sim.model._model, sim.data._data, state, spec)
        metadata = {
            "version": 1,
            "bddl_file": self.env.env.bddl_file_name,
            "goal": goal,
            "stage": self._stage,
            "error": str(error),
            "template": self.templates[predicate_key(goal)],
        }
        np.savez_compressed(
            path,
            state=self.env.get_sim_state(),
            integration_state=state,
            body_pos=sim.model.body_pos,
            body_quat=sim.model.body_quat,
            site_rgba=sim.model.site_rgba,
            model_xml=np.asarray(self.env.env.model.get_xml()),
            metadata=np.asarray(json.dumps(metadata)),
        )
        return path

    def _current_prompt(self) -> str:
        if self._stage_prompts is None:
            return self.env.language_instruction
        return self._stage_prompts[self._stage]

    def begin_atomic_sequence(self) -> tuple[dict, str]:
        self._stage = self._stage_steps = self._hold = 0
        self._waiting_for_policy = self._finished = False
        self._goal_generation_error = ""
        self._goal_failure_path = ""
        self._active = True
        self._last_obs = self.env.env._get_observations()
        self._select_goal()
        return self._observation(), self._current_prompt()

    def resume_atomic_sequence(self) -> None:
        self._waiting_for_policy = False

    def _observation(self) -> dict:
        return {**self._last_obs, "goal_image": self._goal_image}

    def step(self, action: np.ndarray) -> tuple:
        if not self._active:
            return self.env.step(action)
        reward, info = 0.0, {}
        if not self._finished and not self._waiting_for_policy:
            self._last_obs, reward, _, info = self.env.step(action)
            self._stage_steps += 1
            goal = self.stages[self._stage]
            self._hold = self._hold + 1 if self._stage_complete(goal) else 0
            required_hold = 1 if goal[0] == "pick" else self.completion_hold_steps
            if self._hold >= required_hold:
                self._stage += 1
                self._stage_steps = self._hold = 0
                self._select_goal()
                self._waiting_for_policy = True
            if self._stage_steps >= self.max_steps_per_subgoal:
                self._finished = True
        info.update(
            atomic_task_description=self._current_prompt(),
            goal_image_stage=self._stage,
            goal_generation_failed=bool(self._goal_generation_error),
            goal_generation_error=self._goal_generation_error,
            goal_failure_path=self._goal_failure_path,
        )
        success = self.env.check_success() and not self._goal_generation_error
        return self._observation(), reward, bool(success), info


def settle_pro_scene(env: Any, steps: int, open_gripper: bool) -> tuple[dict, bool]:
    """Retry only a reset that ejects a target before the first policy action."""
    if steps < 1:
        raise ValueError("PRO settling requires at least one wait step")
    base = env.env if isinstance(env, ProGoalSequenceEnv) else env
    goals = (
        env.native_goals
        if isinstance(env, ProGoalSequenceEnv)
        else robosuite_parse_problem(base.env.bddl_file_name)["goal_state"]
    )
    targets = {g[1] for g in goals if g[0].lower() in {"in", "on"}}
    initial = {name: state_transform(base, name)[0][:2] for name in targets}
    action = np.zeros(7)
    if open_gripper:
        action[-1] = -1

    def wait(count):
        for _ in range(count):
            obs, _, _, _ = base.step(action.copy())
        return obs

    sim = base.sim
    model, data = sim.model._model, sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    saved = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, saved, spec)
    clocks = base.env.timestep, base.env.cur_time, base.env.done
    obs = wait(steps)
    lost = [
        name
        for name, xy in initial.items()
        if np.linalg.norm(xy) <= 0.8
        and np.linalg.norm(state_transform(base, name)[0][:2]) > 0.8
    ]
    if not lost:
        return obs, False

    # Some PRO init files start with intersecting collision meshes. Replay the
    # same trial once with softer contacts only during early settling. Never
    # change the slot, resample the layout or override contacts in a rollout.
    get_logger().warning(
        "Retrying PRO reset after ejection of %s in %s", lost, base.env.bddl_file_name
    )
    mujoco.mj_setState(model, data, saved, spec)
    base.env.timestep, base.env.cur_time, base.env.done = clocks
    sim.forward()
    opt = model.opt
    flags, solref = opt.enableflags, opt.o_solref.copy()
    early = (steps + 1) // 2
    try:
        opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
        opt.o_solref[:] = [0.02, 1.0]
        obs = wait(early)
    finally:
        opt.enableflags = flags
        opt.o_solref[:] = solref
    if steps > early:
        obs = wait(steps - early)
    return obs, True
