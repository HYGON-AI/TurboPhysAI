"""将本地 DROID RLDS 轨迹转换成 Spirit-Franka 使用的 LeRobot v2.1 数据集。

使用方法（Linux，推荐 Python 3.11）
    在 model_examples/Spirit-v1.8 目录中安装依赖并运行。
    默认从 /workspace/spirit-v1.8 加载 frankarobot。其他路径请设置 SPIRIT_ROOT。
    python -m pip install -r requirements.txt

转换 100 条样例供 run.sh 使用
    python convert_droid.py /workspace/datasets/droid_100/1.0.0 /workspace/datasets/droid_100_spirit_franka --weighted

    Franka 的 sample_weights_cfg 加载器需要 --weighted 生成 cam_high 等短列名和分组的状态、动作列。
    省略该选项会生成带 observation.images. 前缀的普通格式。加上 --labeled-only 可仅保留全程有指令的轨迹。

转换全量数据
    python convert_droid.py /workspace/datasets/droid/1.0.1 /workspace/datasets/droid_full_spirit_franka --weighted

第一个路径指向含 dataset_info.json 和 TFRecord 分片的输入目录；第二个路径是新的输出目录。
输入和输出可以在不同磁盘上。转换中断后，使用相同路径和选项重跑即可从最近完成的分片继续。
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2
import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from tfrecord import example_pb2
from tfrecord.reader import tfrecord_iterator

SPIRIT_ROOT = Path(os.environ.get("SPIRIT_ROOT", "/workspace/spirit-v1.8")).expanduser()
if not (SPIRIT_ROOT / "frankarobot").is_dir():
    raise SystemExit(f"找不到 {SPIRIT_ROOT / 'frankarobot'}，请将 SPIRIT_ROOT 设为 Spirit-v1.8 源码根目录。")
sys.path.insert(0, str(SPIRIT_ROOT.resolve()))

from frankarobot import IMAGE_KEYS
from frankarobot.processing import FrankaProcessor, transform_pose

CAMERAS = ("exterior_image_1_left", "wrist_image_left", "exterior_image_2_left")
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
IMAGE_SHAPE = (180, 320, 3)
FPS = 15

# Absolute model-frame channels read by the stock weighted Franka recipe.
# Missing command columns tell the reader which action dimensions to mask.
WEIGHTED_STATE = {
    "leftarm_state_parent_cart_pos": slice(0, 6),
    "leftarm_gripper_state_pos": slice(6, 7),
    "rightarm_state_parent_cart_pos": slice(7, 13),
    "rightarm_gripper_state_pos": slice(13, 14),
    "torso_state_parent_cart_pos": slice(14, 20),
}
WEIGHTED_ACTION = {
    "leftarm_cmd_parent_cart_pos": slice(0, 6),
    "leftarm_gripper_cmd_pos": slice(6, 7),
}


def camera_keys(weighted):
    return [key.removeprefix("observation.images.") for key in IMAGE_KEYS] if weighted else IMAGE_KEYS


def model_vectors(fields, group):
    def floats(name, width):
        values = fields[f"steps/{group}/{name}"].float_list.value
        return np.asarray(values, dtype=np.float64).reshape(-1, width)

    pose = transform_pose(floats("cartesian_position", 6))
    pose[:, 3:6] = Rotation.from_euler("xyz", pose[:, 3:6]).as_rotvec()
    scale = FrankaProcessor().gripper_scale
    gripper = (1 - floats("gripper_position", 1)) * scale
    result = np.zeros((len(pose), 20), dtype=np.float32)
    result[:, :6] = pose
    result[:, 6:7] = gripper
    if group == "observation":
        result[:, 7:13] = pose
        result[:, 7] *= -1
        result[:, 13] = scale
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite {group} data")
    return result


def numeric_stats(values):
    values = np.asarray(values, dtype=np.float64).reshape(len(values), -1)
    return {
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "count": [len(values)],
    }


def image_stats(frames):
    # Per-channel statistics on evenly spaced RGB images, in LeRobot's [0, 1] units.
    samples = np.linspace(0, len(frames) - 1, min(len(frames), 32), dtype=int)
    pixels = []
    for i in samples:
        image = cv2.imdecode(np.frombuffer(frames[i], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != IMAGE_SHAPE:
            raise ValueError("Unexpected DROID camera frame")
        pixels.append(image[::4, ::4, ::-1].reshape(-1, 3))
    stats = numeric_stats(np.concatenate(pixels) / 255)
    for key in ("min", "max", "mean", "std"):
        stats[key] = np.asarray(stats[key]).reshape(3, 1, 1).tolist()
    stats["count"] = [len(samples)]
    return stats


def schema(weighted=False):
    scalars = {
        "timestamp": "float32",
        **{k: "int64" for k in ("episode_index", "frame_index", "index", "task_index")},
    }
    vectors = {
        "observation.state": ("float32", 20),
        "action": ("float32", 20),
        "action_mask": ("bool", 20),
    }
    if weighted:
        vectors = {
            key: ("float32", span.stop - span.start)
            for key, span in (WEIGHTED_STATE | WEIGHTED_ACTION).items()
        }
    features, arrow = {}, {}
    for key, dtype in scalars.items():
        features[key] = {"dtype": dtype, "shape": [1], "names": None}
        arrow[key] = datasets.Value(dtype)
    for key, (dtype, width) in vectors.items():
        features[key] = {"dtype": dtype, "shape": [width], "names": None}
        arrow[key] = datasets.Sequence(datasets.Value(dtype), length=width)
    for key in camera_keys(weighted):
        features[key] = {
            "dtype": "image",
            "shape": list(IMAGE_SHAPE),
            "names": ["height", "width", "channels"],
        }
        arrow[key] = datasets.Image()
    return features, datasets.Features(arrow).arrow_schema


def write_row(stream, row):
    stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def write_episode(fields, out, ep, total, tasks, arrow, logs, labeled_only, weighted=False):
    state = model_vectors(fields, "observation")
    target = model_vectors(fields, "action_dict")
    n = len(state)
    if not n or n != len(target):
        raise ValueError("Invalid episode length")
    variants = []
    for suffix in ("", "_2", "_3"):
        texts = fields["steps/language_instruction" + suffix].bytes_list.value
        if len(texts) != n:
            raise ValueError("Instruction length mismatch")
        variants.append([v.decode("utf-8").strip() for v in texts])
    labels = [next((v for v in options if v), "") for options in zip(*variants, strict=True)]
    if labeled_only and not all(labels):
        return None
    ids = []
    for text in labels:
        if text not in tasks:
            tasks[text] = len(tasks)
            write_row(logs["tasks"], {"task_index": tasks[text], "task": text})
        ids.append(tasks[text])
    rows = {
        "timestamp": np.arange(n, dtype=np.float32) / FPS,
        "episode_index": np.full(n, ep),
        "frame_index": np.arange(n),
        "index": np.arange(total, total + n),
        "task_index": ids,
    }
    if weighted:
        rows.update({key: state[:, span] for key, span in WEIGHTED_STATE.items()})
        rows.update({key: target[:, span] for key, span in WEIGHTED_ACTION.items()})
    else:
        mask = np.zeros_like(target, dtype=bool)
        mask[:, :7] = True
        rows.update({"observation.state": state, "action": target, "action_mask": mask})
    stats = {key: numeric_stats(values) for key, values in rows.items()}
    for key, name in zip(camera_keys(weighted), CAMERAS, strict=True):
        frames = fields[f"steps/observation/{name}"].bytes_list.value
        if len(frames) != n:
            raise ValueError(f"Camera length mismatch: {name}")
        stats[key] = image_stats(frames)
        rows[key] = [{"bytes": value, "path": None} for value in frames]
    arrays = []
    for field in arrow:
        column = rows[field.name]
        if pa.types.is_fixed_size_list(field.type):
            column = pa.FixedSizeListArray.from_arrays(pa.array(column.ravel()), field.type.list_size)
        arrays.append(pa.array(column, type=field.type))
    path = out / DATA_PATH.format(episode_chunk=ep // 1000, episode_index=ep)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(arrays, schema=arrow), path, compression="snappy", row_group_size=32)
    write_row(
        logs["episodes"],
        {
            "episode_index": ep,
            "tasks": list(dict.fromkeys(labels)),
            "length": n,
            "droid_file_path": fields["episode_metadata/file_path"].bytes_list.value[0].decode(),
            "instruction_variants": list(dict.fromkeys(t for variant in variants for t in variant if t)),
        },
    )
    write_row(logs["episodes_stats"], {"episode_index": ep, "stats": stats})
    return n


def save_progress(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data))
    pending.replace(path)


def convert(source, destination, work, labeled_only, weighted=False):
    metadata = (source / "dataset_info.json").read_bytes()
    dataset = json.loads(metadata)
    split = next(s for s in dataset["splits"] if s["name"] == "train")
    lengths = list(map(int, split["shardLengths"]))
    shards = [
        source / f"{dataset['name']}-train.tfrecord-{i:05d}-of-{len(lengths):05d}"
        for i in range(len(lengths))
    ]
    if not shards or not all(path.is_file() for path in shards):
        raise ValueError("Incomplete RLDS train split; finish the download first")
    source_key = hashlib.sha256(metadata + (source / "features.json").read_bytes())
    for path in shards:
        stat = path.stat()
        source_key.update(f"{path.name}/{stat.st_size}/{stat.st_mtime_ns}\n".encode())
    settings = [str(source.resolve()), source_key.hexdigest(), labeled_only, 1]
    if weighted:
        settings.append("weighted")

    out = work / "dataset"
    meta = out / "meta"
    meta.mkdir(exist_ok=True, parents=True)
    names = ("tasks", "episodes", "episodes_stats")
    progress_file = work / "progress.json"
    if progress_file.exists():
        progress = json.loads(progress_file.read_text())
        if progress["settings"] != settings:
            raise ValueError(
                "Partial conversion belongs to different input or options; choose another destination"
            )
    else:
        progress = {
            "settings": settings,
            "shard": 0,
            "episodes": 0,
            "frames": 0,
            "offsets": dict.fromkeys(names, 0),
        }
        save_progress(progress_file, progress)
    ep, total = progress["episodes"], progress["frames"]
    features, arrow = schema(weighted)
    with ExitStack() as stack:
        logs = {}
        for name in names:
            stream = stack.enter_context((meta / f"{name}.jsonl").open("a+b"))
            if stream.tell() < progress["offsets"][name]:
                raise OSError(f"Incomplete conversion metadata: {name}")
            stream.truncate(progress["offsets"][name])
            stream.seek(0, os.SEEK_END)
            logs[name] = stream
        logs["tasks"].seek(0)
        tasks = {}
        for line in logs["tasks"]:
            row = json.loads(line)
            tasks[row["task"]] = row["task_index"]
        for i in range(progress["shard"], len(shards)):
            count = 0
            for record in tfrecord_iterator(str(shards[i]), None):
                count += 1
                fields = example_pb2.Example.FromString(bytes(record)).features.feature
                n = write_episode(fields, out, ep, total, tasks, arrow, logs, labeled_only, weighted)
                if n is not None:
                    total += n
                    ep += 1
            if count != lengths[i]:
                raise ValueError(f"{shards[i].name}: found {count} episodes, expected {lengths[i]}")
            for stream in logs.values():
                stream.flush()
            progress.update(
                shard=i + 1, episodes=ep, frames=total, offsets={k: f.tell() for k, f in logs.items()}
            )
            save_progress(progress_file, progress)
            print(f"Shard {i + 1}/{len(shards)}: {ep} episodes, {total} frames", flush=True)
    if not ep:
        raise ValueError("No selected episodes")
    info = {
        "codebase_version": "v2.1",
        "robot_type": "franka",
        "total_episodes": ep,
        "total_frames": total,
        "total_tasks": len(tasks),
        "total_videos": 0,
        "total_chunks": (ep + 999) // 1000,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{ep}"},
        "data_path": DATA_PATH,
        "video_path": None,
        "features": features,
        "droid_camera_mapping": dict(zip(camera_keys(weighted), CAMERAS, strict=True)),
    }
    if weighted:
        info["dagger_type"] = "teleop"
    else:
        info["spirit_action_convention"] = "franka_absolute_model_frame"
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    out.rename(destination)
    progress_file.unlink()
    print(f"Saved {ep} episodes ({total} frames) to {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--weighted", action="store_true", help="Use the stock Franka weighted training schema")
    parser.add_argument(
        "--labeled-only", action="store_true", help="Include only episodes with instructions throughout"
    )
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new destination directory")
    work = args.destination.with_name("." + args.destination.name + ".partial")
    work.mkdir(parents=True, exist_ok=True)
    fd = os.open(work, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        convert(args.source, args.destination, work, args.labeled_only, args.weighted)
        work.rmdir()
    finally:
        os.close(fd)
