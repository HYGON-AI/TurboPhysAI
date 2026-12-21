# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
# Adapted for FastWAM uint8 video decoding and timestamp selection.
import importlib
import logging
import warnings
from pathlib import Path

import av
import torch
import torchvision


def get_safe_default_codec():
    if importlib.util.find_spec("torchcodec"):
        return "torchcodec"
    else:
        logging.warning(
            "'torchcodec' is not available in your platform, falling back to 'pyav' as a default decoder"
        )
        return "pyav"


def decode_video_frames(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str | None = None,
    *,
    return_uint8: bool = False,
) -> torch.Tensor:
    """
    Decodes video frames using the specified backend.

    Args:
        video_path (Path): Path to the video file.
        timestamps (list[float]): List of timestamps to extract frames.
        tolerance_s (float): Allowed deviation in seconds for frame retrieval.
        return_uint8: Keep decoded pixels in [0, 255] instead of normalizing to float.
        backend (str, optional): Backend to use for decoding. Defaults to "torchcodec" when available in the platform; otherwise, defaults to "pyav"..

    Returns:
        torch.Tensor: Decoded frames.

    Currently supports torchcodec on cpu and pyav.
    """
    if backend is None:
        backend = get_safe_default_codec()
    if backend == "torchcodec":
        try:
            return decode_video_frames_torchcodec(
                video_path, timestamps, tolerance_s, return_uint8=return_uint8
            )
        except Exception as err:
            warnings.warn(
                f"torchcodec video decode failed ({type(err).__name__}: {err}); falling back to torchvision/pyav."
            )
            backend = "pyav"
    if backend not in ("pyav", "video_reader"):
        raise ValueError(f"Unsupported video backend: {backend}")
    return decode_video_frames_torchvision(
        video_path, timestamps, tolerance_s, backend, return_uint8=return_uint8
    )


def decode_video_frames_torchvision(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    backend: str = "pyav",
    log_loaded_timestamps: bool = False,
    *,
    return_uint8: bool = False,
) -> torch.Tensor:
    """Decode from the preceding keyframe through the last requested timestamp."""
    if not timestamps:
        raise ValueError("`timestamps` cannot be empty.")
    first_ts, last_ts = min(timestamps), max(timestamps)
    loaded_frames, loaded_ts = [], []

    # Recent torchvision builds no longer expose VideoReader.
    if backend == "pyav" or not hasattr(torchvision.io, "VideoReader"):
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            container.seek(int(first_ts / stream.time_base), stream=stream)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                loaded_ts.append(frame.time)
                loaded_frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1))
                if frame.time >= last_ts:
                    break
    else:
        torchvision.set_video_backend(backend)
        reader = torchvision.io.VideoReader(str(video_path), "video")
        reader.seek(first_ts)
        for frame in reader:
            loaded_ts.append(frame["pts"])
            loaded_frames.append(frame["data"])
            if frame["pts"] >= last_ts:
                break

    if log_loaded_timestamps:
        logging.info("Loaded timestamps: %s", loaded_ts)
    if not loaded_frames:
        raise ValueError(f"No frames decoded from {video_path} at {first_ts}s")

    return _select_video_frames(
        loaded_frames,
        loaded_ts,
        timestamps,
        tolerance_s,
        video_path,
        backend,
        log_loaded_timestamps,
        return_uint8,
    )


def decode_video_frames_torchcodec(
    video_path: Path | str,
    timestamps: list[float],
    tolerance_s: float,
    device: str = "cpu",
    log_loaded_timestamps: bool = False,
    *,
    return_uint8: bool = False,
) -> torch.Tensor:
    """Loads frames associated with the requested timestamps of a video using torchcodec.

    Note: Setting device="cuda" outside the main process, e.g. in data loader workers, will lead to CUDA initialization errors.

    Note: Video benefits from inter-frame compression. Instead of storing every frame individually,
    the encoder stores a reference frame (or a key frame) and subsequent frames as differences relative to
    that key frame. As a consequence, to access a requested frame, we need to load the preceding key frame,
    and all subsequent frames until reaching the requested frame. The number of key frames in a video
    can be adjusted during encoding to take into account decoding time and video size in bytes.
    """

    if importlib.util.find_spec("torchcodec"):
        from torchcodec.decoders import VideoDecoder
    else:
        raise ImportError("torchcodec is required but not available.")

    # initialize video decoder
    decoder = VideoDecoder(video_path, device=device, seek_mode="approximate")
    average_fps = decoder.metadata.average_fps
    frame_indices = [round(ts * average_fps) for ts in timestamps]
    batch = decoder.get_frames_at(indices=frame_indices)
    loaded_ts = batch.pts_seconds.tolist()
    if log_loaded_timestamps:
        logging.info("Loaded timestamps: %s", loaded_ts)

    return _select_video_frames(
        batch.data,
        loaded_ts,
        timestamps,
        tolerance_s,
        video_path,
        "torchcodec",
        log_loaded_timestamps,
        return_uint8,
    )


def _select_video_frames(
    frames,
    loaded_ts,
    timestamps,
    tolerance_s,
    video_path,
    backend,
    log_loaded_timestamps,
    return_uint8,
):
    """Match requested timestamps, including repeated indices at episode boundaries."""
    query = torch.tensor(timestamps, dtype=torch.float32)
    loaded = torch.tensor(loaded_ts, dtype=torch.float32)
    distances, indices = torch.cdist(query[:, None], loaded[:, None], p=1).min(1)
    valid = distances < tolerance_s
    if not valid.all():
        raise ValueError(
            f"Video timestamps outside tolerance {tolerance_s}s: {distances[~valid]} "
            f"({video_path}, backend={backend}, requested={query}, loaded={loaded})"
        )
    if log_loaded_timestamps:
        logging.info("Closest timestamps: %s", loaded[indices])

    pixels = torch.stack([frames[i] for i in indices])
    return pixels if return_uint8 else pixels.float() / 255
