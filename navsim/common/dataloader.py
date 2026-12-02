from __future__ import annotations

from typing import Any, Dict, List
from pathlib import Path

from tqdm import tqdm
import pickle
import lzma

from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig
from navsim.planning.metric_caching.metric_cache import MetricCache


def filter_scenes(
    data_path: Path, scene_filter: SceneFilter
) -> Dict[str, List[Dict[str, Any]]]:

    def split_list(
        input_list: List[Any], num_frames: int, frame_interval: int
    ) -> List[List[Any]]:

        return [
            input_list[i : i + num_frames]
            for i in range(0, len(input_list), frame_interval)
        ]

    filtered_scenes: Dict[str, Scene] = {}
    stop_loading: bool = False

    log_files = list(data_path.iterdir())
    if scene_filter.log_names is not None:
        log_files = [
            log_file
            for log_file in log_files
            if log_file.name.replace(".pkl", "") in scene_filter.log_names
        ]

    if scene_filter.tokens is not None:
        filter_tokens = True
        tokens = set(scene_filter.tokens)
    else:
        filter_tokens = False

    for log_pickle_path in tqdm(log_files, desc="Loading logs"):

        scene_dict_list = pickle.load(open(log_pickle_path, "rb"))
        for frame_list in split_list(
            scene_dict_list, scene_filter.num_frames, scene_filter.frame_interval
        ):

            if len(frame_list) < scene_filter.num_frames:
                continue

            if (
                scene_filter.has_route
                and len(
                    frame_list[scene_filter.num_history_frames - 1]["roadblock_ids"]
                )
                == 0
            ):
                continue

            token = frame_list[scene_filter.num_history_frames - 1]["token"]
            if filter_tokens and token not in tokens:
                continue

            filtered_scenes[token] = frame_list

            if (scene_filter.max_scenes is not None) and (
                len(filtered_scenes) >= scene_filter.max_scenes
            ):
                stop_loading = True
                break

        if stop_loading:
            break

    return filtered_scenes


class SceneLoader:

    def __init__(
        self,
        data_path: Path,
        sensor_blobs_path: Path,
        scene_filter: SceneFilter,
        sensor_config: SensorConfig = SensorConfig.build_no_sensors(),
    ):

        self.scene_frames_dicts = filter_scenes(data_path, scene_filter)
        self._sensor_blobs_path = sensor_blobs_path
        self._scene_filter = scene_filter
        self._sensor_config = sensor_config

    @property
    def tokens(self) -> List[str]:

        return list(self.scene_frames_dicts.keys())

    def __len__(self) -> int:

        return len(self.tokens)

    def __getitem__(self, idx) -> str:

        return self.tokens[idx]

    def get_scene_from_token(self, token: str) -> Scene:

        assert token in self.tokens
        return Scene.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            num_future_frames=self._scene_filter.num_future_frames,
            sensor_config=self._sensor_config,
        )

    def get_agent_input_from_token(self, token: str) -> AgentInput:

        assert token in self.tokens
        return AgentInput.from_scene_dict_list(
            self.scene_frames_dicts[token],
            self._sensor_blobs_path,
            num_history_frames=self._scene_filter.num_history_frames,
            sensor_config=self._sensor_config,
        )

    def get_tokens_list_per_log(self) -> Dict[str, List[str]]:

        tokens_per_logs: Dict[str, List[str]] = {}
        for token, scene_dict_list in self.scene_frames_dicts.items():
            log_name = scene_dict_list[0]["log_name"]
            if tokens_per_logs.get(log_name):
                tokens_per_logs[log_name].append(token)
            else:
                tokens_per_logs.update({log_name: [token]})
        return tokens_per_logs


class MetricCacheLoader:

    def __init__(self, cache_path: Path, file_name: str = "metric_cache.pkl"):

        self._file_name = file_name
        self.metric_cache_paths = self._load_metric_cache_paths(cache_path)

    def _load_metric_cache_paths(self, cache_path: Path) -> Dict[str, Path]:

        cache_path = Path(cache_path)
        metadata_dir = cache_path / "metadata"
        metadata_files = (
            sorted(metadata_dir.glob("*.csv")) if metadata_dir.is_dir() else []
        )
        paths = {}
        for metadata_file in metadata_files:
            for entry in metadata_file.read_text().splitlines()[1:]:
                original = Path(entry.strip())
                if len(original.parts) < 4:
                    continue
                relocated = cache_path.joinpath(*original.parts[-4:])
                candidate = relocated if relocated.is_file() else original
                if candidate.is_file():
                    token = candidate.parent.name
                    if (
                        token in paths
                        and Path(paths[token]).resolve() != candidate.resolve()
                    ):
                        raise ValueError("同一token对应多个官方评分缓存：" + token)
                    paths[token] = str(candidate)
        if not metadata_files:
            for candidate in sorted(cache_path.rglob(self._file_name)):
                token = candidate.parent.name
                if (
                    token in paths
                    and Path(paths[token]).resolve() != candidate.resolve()
                ):
                    raise ValueError("同一token对应多个官方评分缓存：" + token)
                paths[token] = str(candidate)
        return paths

    @property
    def tokens(self) -> List[str]:

        return list(self.metric_cache_paths.keys())

    def __len__(self):

        return len(self.metric_cache_paths)

    def __getitem__(self, idx: int) -> MetricCache:

        return self.get_from_token(self.tokens[idx])

    def get_from_token(self, token: str) -> MetricCache:

        with lzma.open(self.metric_cache_paths[token], "rb") as f:
            metric_cache: MetricCache = pickle.load(f)
        return metric_cache

    def to_pickle(self, path: Path) -> None:

        full_metric_cache = {}
        for token in tqdm(self.tokens):
            full_metric_cache[token] = self.get_from_token(token)
        with open(path, "wb") as f:
            pickle.dump(full_metric_cache, f)
