"""Recorded rigid-object trajectories, with fixed material point identities.

Unlike :func:`picture_flow.plan`, these helpers consume demonstration futures.
They are for supervision and offline references, not online motion planning.
"""
import numpy as np

from .core import boundary


def _array(value, name, shape_tail):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != len(shape_tail) + 1 or result.shape[1:] != shape_tail:
        raise ValueError(f"{name} must have shape [L,{','.join(map(str, shape_tail))}]")
    if len(result) == 0 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be nonempty and finite")
    return result


def poses_to_flow(poses_env, timestamps, local_points_env=None, image_size=(96, 96)):
    """Transform the SAME local points at every recorded pose, without dynamics.

    Poses use the Pymunk body geometric origin, not the center of mass; angles
    are radians, x right and y down. ``image_size`` is (width, height) for the
    standard uncropped 512 x 512 PushT camera. The current frame is included.
    """
    poses = _array(poses_env, "poses_env", (3,))
    times = np.asarray(timestamps, dtype=np.float64)
    if (times.shape != (len(poses),) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("timestamps must be finite, strictly increasing, and match poses")
    points = _array(boundary() if local_points_env is None else local_points_env,
                    "local_points_env", (2,))
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(0)) < 2:
        raise ValueError("At least three non-collinear local points required")
    size = np.asarray(image_size, dtype=np.float64)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("image_size must be positive (width, height)")
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    rotations = np.stack([c, -s, s, c], axis=-1).reshape(-1, 2, 2)
    world = np.einsum("lij,nj->nli", rotations, points) + poses[None, :, :2]
    return dict(X=world * (size / 512), X_env=world,
                poses_env=poses.copy(), timestamps=times.copy(),
                local_points_env=points.copy(), image_size=size.copy())


def flow_window(flow, start, horizon, stride=1, pad=False):
    """Slice one episode; horizon counts positions including the starting frame.

    Tail padding repeats the final observed pose/time but marks it invalid.
    Never concatenate episodes before calling this helper. ``transition_valid``
    refers to consecutive selected positions, not the native stored actions
    when stride > 1. Actions/contact labels must be aligned separately.
    """
    axis = 'progress' if 'progress' in flow else 'timestamps'
    length = len(flow[axis])
    if (not all(isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                for v in (start, horizon, stride))
            or not 0 <= start < length or horizon < 1 or stride < 1):
        raise ValueError("Invalid start, horizon or stride")
    requested = start + np.arange(horizon) * stride
    valid = requested < length
    if not pad and not valid.all():
        raise ValueError("Window crosses episode end; shorten it or request padding")
    indices = np.minimum(requested, length - 1)
    transition_valid = valid[:-1] & valid[1:]
    result = dict(X=np.asarray(flow["X"])[:, indices].copy(),
                X_env=np.asarray(flow["X_env"])[:, indices].copy(),
                poses_env=np.asarray(flow["poses_env"])[indices].copy(),
                local_points_env=np.asarray(flow["local_points_env"]).copy(),
                image_size=np.asarray(flow["image_size"]).copy(),
                source_indices=indices, valid=valid, transition_valid=transition_valid)
    result[axis] = np.asarray(flow[axis])[indices].copy()
    for key in ['motion_distance_env', 'source_left_frame', 'source_right_frame', 'source_alpha']:
        if key in flow:
            result[key] = np.asarray(flow[key])[indices].copy()
    return result


def resample_flow(flow, sample_times):
    """Resample poses then transform points; no extrapolation or goal snapping.

    Wrapped angles are unwrapped assuming less than pi rotation between native
    frames. Times are actual seconds, including both endpoints when requested.
    This creates an interpolated reference, not additional measured frames.
    """
    if 'progress' in flow:
        raise ValueError('Motion-progress flow has no physical timestamps; choose --steps when exporting')
    times = np.asarray(flow["timestamps"], dtype=np.float64)
    sample = np.asarray(sample_times, dtype=np.float64)
    if (sample.ndim != 1 or len(sample) == 0 or not np.isfinite(sample).all()
            or np.any(np.diff(sample) <= 0)
            or sample[0] < times[0] or sample[-1] > times[-1]):
        raise ValueError("Sample times must increase within the recorded time range")
    poses = np.asarray(flow["poses_env"], dtype=np.float64).copy()
    poses[:, 2] = np.unwrap(poses[:, 2])
    sampled = np.column_stack([np.interp(sample, times, poses[:, i]) for i in range(3)])
    return poses_to_flow(sampled, sample, flow["local_points_env"], flow["image_size"])


def object_motion_flow(poses_env, local_points_env=None, steps=128, image_size=(96, 96)):
    """Parameterize a complete T path by object motion, independently of time.

    Each edge's length is the RMS displacement of the SAME material points.
    Zero-motion edges consume no progress, including pusher-only waiting.
    Uniform progress samples interpolate translation and unwrapped rotation,
    then transform material points. All moving source knots are retained too.
    ``source_*`` fields trace interpolation to source frames, not control time.
    A fully static episode returns one position and ``has_motion=False``.
    """
    if not isinstance(steps, (int, np.integer)) or isinstance(steps, bool) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    poses = _array(poses_env, "poses_env", (3,)).copy()
    poses[:, 2] = np.unwrap(poses[:, 2])
    native = poses_to_flow(poses, np.arange(len(poses), dtype=float), local_points_env, image_size)
    increments = np.sqrt(np.mean(np.sum(np.diff(native['X_env'], axis=1) ** 2, axis=-1), axis=0))
    # Only machine-scale immobility is removed, not slow motion or rotations.
    epsilon = 1e-10
    active = np.flatnonzero(increments > epsilon)
    if len(active):
        cumulative = np.r_[0., np.cumsum(increments[active])]
        distance = np.linspace(0., cumulative[-1], steps)
        segments = np.minimum(np.searchsorted(cumulative[1:], distance, side='right'), len(active) - 1)
        left = active[segments]
        right = left + 1
        alpha = np.clip((distance - cumulative[segments]) / increments[left], 0., 1.)
        sampled = poses[left] + alpha[:, None] * (poses[right] - poses[left])
        # Retain the demonstration endpoints, including stationary tails.
        sampled[0], sampled[-1] = poses[0], poses[-1]
        left[0] = right[0] = 0
        left[-1] = right[-1] = len(poses) - 1
        alpha[0] = alpha[-1] = 0.
        knot_frames = np.r_[0, active + 1]
        knot_frames[-1] = len(poses) - 1
        progress = distance / cumulative[-1]
        path_progress = cumulative / cumulative[-1]
    else:
        sampled = poses[:1].copy()
        distance = progress = path_progress = np.zeros(1)
        left = right = knot_frames = np.zeros(1, dtype=np.int64)
        alpha = np.zeros(1)
    result = poses_to_flow(sampled, np.arange(len(sampled), dtype=float),
                           native['local_points_env'], image_size)
    del result['timestamps']
    result.update(progress=progress, motion_distance_env=distance,
                  motion_length_env=np.array(float(increments[active].sum())),
                  has_motion=np.array(bool(len(active))),
                  source_left_frame=left, source_right_frame=right, source_alpha=alpha,
                  path_poses_env=poses[knot_frames], path_progress=path_progress,
                  path_source_frame=knot_frames,
                  source_position_count=np.array(len(poses), dtype=np.int64),
                  stationary_edge_count=np.array(len(increments) - len(active), dtype=np.int64),
                  discarded_motion_env=np.array(float(increments[increments <= epsilon].sum())))
    return result


def split_episodes(episode_ids, validation_fraction=.1, test_fraction=.1, seed=42):
    """Make a reproducible PROJECT split before constructing any windows.

    This cannot remove overlap with externally pretrained models' training sets.
    """
    ids = np.asarray(episode_ids)
    if (ids.ndim != 1 or len(ids) == 0 or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids) or np.any(ids < 0)):
        raise ValueError("episode_ids must be unique nonnegative integers")
    if (not np.isfinite([validation_fraction, test_fraction]).all()
            or min(validation_fraction, test_fraction) < 0
            or validation_fraction + test_fraction >= 1):
        raise ValueError("Split fractions must be nonnegative and sum to less than one")
    shuffled = np.random.default_rng(seed).permutation(np.sort(ids))
    nv, nt = int(round(len(ids) * validation_fraction)), int(round(len(ids) * test_fraction))
    if nv + nt >= len(ids):
        raise ValueError("Split leaves no training episodes")
    return dict(train=sorted(shuffled[nv + nt:].tolist()),
                validation=sorted(shuffled[:nv].tolist()), test=sorted(shuffled[nv:nv + nt].tolist()))
