"""One decision, one real fixed-normal rollout; reward is measured peak coverage."""
from __future__ import annotations

import numpy as np
from gymnasium import Env, spaces

from .dataset import ContactDataset


class ContactTaskEnv(Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, data_root, split="train", *, render_mode=None, verify=True):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or rgb_array")
        self.dataset = ContactDataset(data_root, split, verify=verify)
        if not len(self.dataset):
            raise ValueError("The selected split contains no queries")
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(256)
        self.observation_space = spaces.Dict({
            "points_local": spaces.Box(-np.inf, np.inf, (256, 2), np.float32),
            "normals_local": spaces.Box(-1, 1, (256, 2), np.float32),
            "flow_ref": spaces.Box(-np.inf, np.inf, (256, 2), np.float32),
        })
        self._assets = {}
        self._done = True
        self._render_env = None
        self._last_state = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        from flow_contact_pushany_geometry import load_shape_asset
        options = options or {}
        index = options.get("query_index", int(self.np_random.integers(len(self.dataset))))
        self._task = self.dataset.task(index)
        self._observation = self.dataset.observation(index)
        key = self._task["shape"]["shape_id"]
        if key not in self._assets:
            self._assets[key] = load_shape_asset(self._task["asset_path"])
        self._asset = self._assets[key]
        self._done, self._last_state = False, None
        if self._render_env is not None:
            self._render_env.close(); self._render_env = None
        return {k: v.copy() for k, v in self._observation.items()}, {"shape_id": key, "query_index": int(index)}

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before choosing another contact")
        if not self.action_space.contains(action):
            raise ValueError("action must be a candidate index in [0, 256)")
        from pushany_bank import PrimitiveConfig, collect_candidate
        from pushany_labels import _polygon_at, _local_motion, _peak
        rollout = collect_candidate(self._asset, int(action), object_pose=self._task["initial_pose"],
                                    primitive=PrimitiveConfig(**self._task["primitive"]))
        states = rollout.arrays["states"]
        self._last_state = states[-1].copy()
        initial = states[0, 6:9]
        target_motion = _local_motion(self._task["target_pose_world"][None], initial)[0]
        target = _polygon_at(self._asset, target_motion)
        info = dict(candidate_id=int(action), status=rollout.metadata["status"],
                    numeric_valid=rollout.metadata["numeric_valid"], contact_success=rollout.metadata["contact_success"])
        if rollout.metadata["numeric_valid"]:
            motion = _local_motion(states[:, 6:9], initial)
            coverage = np.array([np.clip(_polygon_at(self._asset, pose).intersection(target).area/target.area, 0, 1)
                                 for pose in motion])
            peak, step = _peak(coverage, 1e-10)
            info.update(coverage_initial=float(coverage[0]), coverage_max=peak,
                        coverage_end=float(coverage[-1]), gain=peak-float(coverage[0]),
                        peak_substep=step, peak_time=float(rollout.arrays["time"][step]))
            reward = peak
        else:
            info.update(coverage_initial=None, coverage_max=None, coverage_end=None,
                        gain=None, peak_substep=None, peak_time=None)
            reward = 0.0
        self._done = True
        return {k: v.copy() for k, v in self._observation.items()}, reward, True, False, info

    def render(self):
        if not hasattr(self, "_asset"):
            return None
        from pushany_env import PushAnyContactEnv
        if self._render_env is None:
            self._render_env = PushAnyContactEnv(self._asset, render_mode="rgb_array", object_pose=self._task["initial_pose"],
                                                 goal_pose=self._task["target_pose_world"])
        if self._last_state is not None and np.isfinite(self._last_state).all():
            state = self._last_state
            self._render_env.agent.position = tuple(state[:2]); self._render_env.agent.angle = state[2]
            self._render_env.block.position = tuple(state[6:8]); self._render_env.block.angle = state[8]
        return self._render_env.render()

    def close(self):
        if self._render_env is not None:
            self._render_env.close(); self._render_env = None
