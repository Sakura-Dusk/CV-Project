"""Optional adapter for the ``lerobot/pusht`` Hugging Face dataset.

The adapter keeps the two signals in the dataset separate.  The first
``observation.state`` is used as the exact physical initialization state,
while the first ``observation.image`` is passed through the RGB pose frontend.
After initialization, the simulator produces new RGB frames and Pymunk owns
the physical state.

The Hugging Face ``datasets`` package is intentionally imported lazily.  The
standard PushT workflow does not need this optional dependency.  The decoded
dataset image is retained for the explicit ``dataset`` initial-frame mode.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import cv2
import numpy as np


@dataclass
class LeRobotPushTEpisode:
    """One episode extracted from a LeRobot PushT dataset split."""

    episode_index: int
    states: np.ndarray
    images: list[np.ndarray]
    source_world_size: float = 512.0
    initial_goal_pose: np.ndarray | None = None

    @property
    def initial_state(self) -> np.ndarray:
        if len(self.states) == 0:
            raise ValueError("LeRobot episode contains no states")
        state = np.asarray(self.states[0], dtype=np.float32)
        if state.shape != (5,):
            raise ValueError(
                "LeRobot PushT observation.state must be [agent_x, agent_y, "
                "block_x, block_y, block_angle]"
            )
        return state.copy()

    @property
    def initial_image(self) -> np.ndarray:
        if not self.images:
            raise ValueError("LeRobot episode contains no RGB images")
        return np.asarray(self.images[0], dtype=np.uint8).copy()

    def state_for_world(self, world_size: float) -> np.ndarray:
        """Scale the 512px LeRobot state into the target simulator canvas."""

        state = self.initial_state
        scale = float(world_size) / float(self.source_world_size)
        result = state.copy()
        result[:4] *= scale
        return result.astype(np.float32)

    def image_for_world(self, world_size: float) -> np.ndarray:
        """Resize the RGB frame so its coordinates match ``world_size``."""

        image = self.initial_image
        scale = float(world_size) / float(self.source_world_size)
        if abs(scale - 1.0) < 1e-8:
            return image
        height, width = image.shape[:2]
        target = (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )
        return cv2.resize(image, target, interpolation=cv2.INTER_LINEAR)


def _decode_video_frame_ffmpeg(video_path: Path, frame_index: int) -> np.ndarray:
    """Decode one RGB frame from LeRobot's AV1 video with ffmpeg.

    The public ``lerobot/pusht`` snapshot uses AV1.  Some OpenCV builds expose
    the container but do not provide an AV1 decoder, while the system ffmpeg
    used in this environment does.  Keeping this helper limited to one frame
    avoids decoding the whole episode when only its endpoint image is needed.
    """

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode the LeRobot AV1 video")
    if frame_index < 0:
        raise ValueError("video frame index must be non-negative")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select=eq(n\\,{int(frame_index)})",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"unable to decode frame {frame_index} from {video_path}"
            + (f": {detail}" if detail else "")
        )
    encoded = np.frombuffer(completed.stdout, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError(f"ffmpeg returned an invalid PNG for frame {frame_index}")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def _read_endpoint_row(endpoints_csv: Path, episode_index: int) -> dict[str, str]:
    if not endpoints_csv.is_file():
        raise FileNotFoundError(f"endpoint CSV does not exist: {endpoints_csv}")
    with endpoints_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "episode_index",
            "first_global_index",
            "start_x_env",
            "start_y_env",
            "start_theta_rad",
            "goal_x_env",
            "goal_y_env",
            "goal_theta_rad",
        }
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"endpoint CSV is missing columns: {', '.join(sorted(missing))}"
            )
        for row in reader:
            if int(row["episode_index"]) == int(episode_index):
                return row
    raise ValueError(f"episode {episode_index} is missing from {endpoints_csv}")


def load_lerobot_pusht_endpoint(
    *,
    root: Path,
    endpoints_csv: Path,
    episode_index: int,
    state_scale: float = 1.0,
) -> LeRobotPushTEpisode:
    """Load one endpoint row, its first RGB frame, and the LeRobot pusher.

    The endpoint CSV contains the exact T start and goal poses.  The public
    LeRobot ``observation.state`` contains only the pusher ``[x, y]``.  This
    function combines those signals into the five-value simulator reset state
    without using the RGB estimate as physical ground truth.
    """

    row = _read_endpoint_row(Path(endpoints_csv), episode_index)
    if state_scale <= 0 or not np.isfinite(state_scale):
        raise ValueError("state_scale must be positive and finite")
    data_files = sorted((Path(root) / "data").glob("chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"no LeRobot Parquet files found below {Path(root) / 'data'}")
    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("endpoint loading requires pandas and pyarrow") from error
    tables = [pd.read_parquet(path) for path in data_files]
    table = pd.concat(tables, ignore_index=True)
    episode_rows = table[table["episode_index"].astype(int) == int(episode_index)]
    if episode_rows.empty:
        raise ValueError(f"episode {episode_index} is empty or does not exist")
    episode_rows = episode_rows.sort_values(
        "frame_index" if "frame_index" in episode_rows.columns else "index"
    )
    pusher = np.asarray(episode_rows.iloc[0]["observation.state"], dtype=np.float32).reshape(-1)
    if pusher.shape != (2,):
        raise ValueError(
            "the public LeRobot PushT observation.state must be [pusher_x, pusher_y]"
        )

    video_files = sorted(
        path
        for path in (Path(root) / "videos").rglob("*")
        if path.suffix.lower() in {".mp4", ".webm", ".avi", ".mkv"}
    )
    if not video_files:
        raise FileNotFoundError(f"no LeRobot video files found below {Path(root) / 'videos'}")
    frame_index = int(row["first_global_index"])
    video_path = video_files[0]
    image = _decode_video_frame_ffmpeg(video_path, frame_index)
    scale = float(state_scale)
    state = np.array(
        [
            float(pusher[0]) * scale,
            float(pusher[1]) * scale,
            float(row["start_x_env"]) * scale,
            float(row["start_y_env"]) * scale,
            float(row["start_theta_rad"]),
        ],
        dtype=np.float32,
    )
    goal = np.array(
        [
            float(row["goal_x_env"]) * scale,
            float(row["goal_y_env"]) * scale,
            float(row["goal_theta_rad"]),
        ],
        dtype=np.float32,
    )
    return LeRobotPushTEpisode(
        episode_index=int(episode_index),
        states=state[None, :],
        images=[image],
        initial_goal_pose=goal,
    )


def _decode_image(value: Any) -> np.ndarray:
    """Decode common Hugging Face image representations into RGB uint8."""

    if isinstance(value, np.ndarray):
        image = value
    elif hasattr(value, "convert"):
        image = np.asarray(value.convert("RGB"))
    elif isinstance(value, dict):
        if value.get("bytes") is not None:
            encoded = np.frombuffer(value["bytes"], dtype=np.uint8)
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("unable to decode image bytes")
            image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        elif value.get("path"):
            decoded = cv2.imread(str(value["path"]), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError(f"unable to read image path {value['path']!r}")
            image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError("unsupported image dictionary")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(value, dtype=np.uint8)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("unable to decode image bytes")
        image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    elif isinstance(value, (str, Path)):
        decoded = cv2.imread(str(value), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError(f"unable to read image path {value!r}")
        image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    else:
        image = np.asarray(value)
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"decoded image must have shape [H, W, 3], got {image.shape}")
    return np.clip(image, 0, 255).astype(np.uint8)


def _load_dataset_rows(repo_id: str, root: Path | None, split: str):
    try:
        from datasets import load_dataset, load_from_disk
    except ImportError as error:
        raise RuntimeError(
            "LeRobot loading requires the optional Hugging Face dependencies. "
            "Install with `python -m pip install datasets huggingface_hub pyarrow`."
        ) from error

    if root is not None and root.exists():
        try:
            dataset = load_from_disk(str(root))
        except Exception:
            dataset = load_dataset(str(root), split=split)
    else:
        dataset = load_dataset(repo_id, split=split)
    if isinstance(dataset, dict):
        if split not in dataset:
            raise ValueError(f"dataset does not contain split {split!r}")
        dataset = dataset[split]
    return dataset


def _load_raw_snapshot_episode(
    root: Path,
    episode_index: int,
    state_scale: float,
) -> LeRobotPushTEpisode:
    """Fallback reader for a raw ``snapshot_download`` directory.

    LeRobot stores states in chunked Parquet files and RGB observations in
    matching chunked videos.  This path avoids requiring the LeRobot Python
    package when the repository snapshot is already present locally.
    """

    try:
        import pandas as pd
    except ImportError as error:
        raise RuntimeError("raw LeRobot loading requires pandas and pyarrow") from error

    parquet_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"no LeRobot Parquet files found below {root / 'data'}")
    tables = []
    for parquet in parquet_files:
        table = pd.read_parquet(parquet)
        table["__parquet_file"] = str(parquet)
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    if "episode_index" not in table.columns:
        raise ValueError("raw LeRobot Parquet data is missing episode_index")
    table = table[table["episode_index"].astype(int) == int(episode_index)]
    if table.empty:
        raise ValueError(f"episode {episode_index} is empty or does not exist")
    table = table.sort_values(
        "frame_index" if "frame_index" in table.columns else "index"
    )

    info_path = root / "meta" / "info.json"
    chunks_size = 1000
    if info_path.is_file():
        try:
            with info_path.open("r", encoding="utf-8") as handle:
                chunks_size = int(json.load(handle).get("chunks_size", chunks_size))
        except (OSError, ValueError, TypeError):
            pass

    video_files = sorted(
        path
        for path in (root / "videos").rglob("*")
        if path.suffix.lower() in {".mp4", ".webm", ".avi", ".mkv"}
    )
    if not video_files:
        raise FileNotFoundError(f"no LeRobot video files found below {root / 'videos'}")

    captures: dict[Path, cv2.VideoCapture] = {}
    states: list[np.ndarray] = []
    images: list[np.ndarray] = []
    try:
        for _, row in table.iterrows():
            state = np.asarray(row["observation.state"], dtype=np.float32).reshape(-1)
            if state.shape != (5,):
                raise ValueError(f"expected five state values, got {state.shape}")
            states.append(state * float(state_scale))

            data_path = Path(str(row["__parquet_file"]))
            expected_name = data_path.stem + ".mp4"
            matching = [path for path in video_files if path.name == expected_name]
            video_path = matching[0] if matching else video_files[0]
            capture = captures.setdefault(video_path, cv2.VideoCapture(str(video_path)))
            if not capture.isOpened():
                raise RuntimeError(f"unable to open LeRobot video {video_path}")
            frame_number = int(row.get("index", len(images))) % max(1, chunks_size)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    f"unable to decode frame {frame_number} from {video_path}"
                )
            images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        for capture in captures.values():
            capture.release()
    return LeRobotPushTEpisode(
        episode_index=int(episode_index),
        states=np.asarray(states, dtype=np.float32),
        images=images,
    )


def load_lerobot_pusht_episode(
    *,
    repo_id: str = "lerobot/pusht",
    root: Path | None = None,
    split: str = "train",
    episode_index: int = 0,
    state_scale: float = 1.0,
    endpoints_csv: Path | None = None,
) -> LeRobotPushTEpisode:
    """Load one LeRobot PushT episode through the Hugging Face API.

    ``state_scale`` is left explicit because raw LeRobot exports can be either
    simulator pixels or a project-specific pre-normalized state.  The default
    ``1.0`` matches the public PushT dataset convention.
    """

    if episode_index < 0:
        raise ValueError("episode_index must be non-negative")
    if state_scale <= 0 or not np.isfinite(state_scale):
        raise ValueError("state_scale must be positive and finite")
    if endpoints_csv is not None:
        if root is None:
            raise ValueError("--lerobot-endpoints requires --lerobot-root")
        return load_lerobot_pusht_endpoint(
            root=Path(root),
            endpoints_csv=Path(endpoints_csv),
            episode_index=episode_index,
            state_scale=state_scale,
        )
    try:
        dataset = _load_dataset_rows(repo_id, root, split)
    except Exception as dataset_error:
        if root is None:
            raise
        try:
            return _load_raw_snapshot_episode(root, episode_index, state_scale)
        except Exception as raw_error:
            raise RuntimeError(
                f"unable to read LeRobot dataset through datasets ({dataset_error}) "
                f"or raw snapshot files ({raw_error})"
            ) from raw_error
    if "observation.state" not in dataset.column_names:
        raise ValueError("LeRobot dataset is missing observation.state")
    image_key = next(
        (key for key in ("observation.image", "observation.images", "image") if key in dataset.column_names),
        None,
    )
    if image_key is None:
        raise ValueError("LeRobot dataset is missing an RGB image column")

    episode_column = "episode_index" if "episode_index" in dataset.column_names else None
    if episode_column is None:
        rows = dataset
    else:
        rows = dataset.filter(lambda value: int(value) == int(episode_index), input_columns=[episode_column])
    if len(rows) == 0:
        raise ValueError(f"episode {episode_index} is empty or does not exist")

    states: list[np.ndarray] = []
    images: list[np.ndarray] = []
    for row in rows:
        state = np.asarray(row["observation.state"], dtype=np.float32).reshape(-1)
        if state.shape != (5,):
            raise ValueError(f"expected five state values, got {state.shape}")
        states.append(state * float(state_scale))
        images.append(_decode_image(row[image_key]))
    return LeRobotPushTEpisode(
        episode_index=int(episode_index),
        states=np.asarray(states, dtype=np.float32),
        images=images,
    )


__all__ = [
    "LeRobotPushTEpisode",
    "load_lerobot_pusht_endpoint",
    "load_lerobot_pusht_episode",
]
