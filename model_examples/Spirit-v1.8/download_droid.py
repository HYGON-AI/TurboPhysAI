"""下载 DROID 官方 RLDS 训练数据，并用官方 MD5 校验每个文件。

使用方法（Linux，Python 3.10 或更高版本）
    在 model_examples/Spirit-v1.8 目录中运行，下载脚本只需要 requests。
    python -m pip install requests

下载 100 条样例（约 2.19 GB）
    python download_droid.py --release sample --root /workspace/datasets

查看全量版大小和目标路径
    python download_droid.py --release full --root /workspace/datasets --list-only

下载全量版（约 1.87 TB，按实际磁盘位置修改 --root）
    python download_droid.py --release full --root /workspace/datasets --workers 8

样例保存在 <root>/droid_100/1.0.0，全量版保存在 <root>/droid/1.0.1。
下载中断后，重新运行同一条命令即可续传。
"""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import requests

BUCKET = "https://storage.googleapis.com"
RELEASES = {"sample": "droid_100/1.0.0", "full": "droid/1.0.1"}
BLOCK = 4 * 1024**2
THREAD = threading.local()


def session():
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    return THREAD.session


def retry(operation):
    for attempt in range(6):
        try:
            return operation()
        except (OSError, requests.RequestException) as exc:
            if attempt == 5 or isinstance(exc, PermissionError):
                raise
            print(f"Retry {attempt + 1}: {exc}", flush=True)
            time.sleep(min(2**attempt, 20))


def list_objects(prefix):
    params = {
        "prefix": prefix,
        "fields": "items(name,generation,size,md5Hash),nextPageToken",
        "maxResults": 1000,
    }
    objects = []

    def fetch_page():
        with session().get(f"{BUCKET}/storage/v1/b/gresearch/o", params=params, timeout=(15, 60)) as response:
            response.raise_for_status()
            return response.json()

    while True:
        page = retry(fetch_page)
        for item in page.get("items", []):
            name = item["name"].removeprefix(prefix)
            if name in ("dataset_info.json", "features.json") or "-train.tfrecord-" in name:
                if Path(name).name != name or not item.get("md5Hash"):
                    raise ValueError(f"Unexpected object metadata: {item}")
                objects.append(item)
        if "nextPageToken" not in page:
            break
        params["pageToken"] = page["nextPageToken"]
    names = [item["name"].removeprefix(prefix) for item in objects]
    if (
        len(names) != len(set(names))
        or not {"dataset_info.json", "features.json"} <= set(names)
        or len(names) <= 2
    ):
        raise ValueError("Incomplete or duplicated GCS listing")
    return objects


def valid(path, size, md5):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode() == md5


def download(obj, destination):
    path = destination / Path(obj["name"]).name
    size, md5 = int(obj["size"]), obj["md5Hash"]
    if valid(path, size, md5):
        return
    # A partial transfer is tied to an immutable object generation.
    part = path.with_name(f".{path.name}.{obj['generation']}.part")
    url = f"{BUCKET}/gresearch/{quote(obj['name'])}"

    def transfer():
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if valid(part, size, md5):
                part.replace(path)
                return
            part.unlink()
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with session().get(
            url, params={"generation": obj["generation"]}, headers=headers, stream=True, timeout=(15, 120)
        ) as response:
            response.raise_for_status()
            if response.status_code == 206:
                if response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                    raise OSError(f"Unexpected byte range for {path.name}")
            elif response.status_code == 200:
                offset = 0
            else:
                raise OSError(f"Unexpected HTTP {response.status_code} for {path.name}")
            with part.open("ab" if offset else "wb") as f:
                for block in response.iter_content(BLOCK):
                    f.write(block)
        if not valid(part, size, md5):
            raise OSError(f"Size or MD5 mismatch for {path.name}")
        part.replace(path)

    retry(transfer)


@contextmanager
def exclusive_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", choices=RELEASES, default="sample")
    parser.add_argument("--root", type=Path, default=Path("datasets"), help="Parent of droid or droid_100")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list-only", action="store_true", help="Show remote size and destination")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    release = RELEASES[args.release]
    objects = list_objects(f"robotics/{release}/")
    destination = (args.root / release).resolve()
    total = sum(int(obj["size"]) for obj in objects)
    print(
        f"gs://gresearch/robotics/{release}/ -> {destination}\n{len(objects)} files, {total:,} bytes",
        flush=True,
    )
    if args.list_only:
        return
    destination.mkdir(parents=True, exist_ok=True)
    with exclusive_directory(destination):
        info = next(o for o in objects if o["name"].endswith("/dataset_info.json"))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(download, o, destination) for o in objects if o is not info]
            for count, future in enumerate(as_completed(futures), 1):
                future.result()
                if count % 10 == 0:
                    print(f"Verified {count}/{len(objects)} files", flush=True)
        download(info, destination)
        metadata = json.loads((destination / "dataset_info.json").read_text())
        split = next(s for s in metadata["splits"] if s["name"] == "train")
        lengths = list(map(int, split["shardLengths"]))
        if len(lengths) != len(objects) - 2:
            raise ValueError("Shard count differs from dataset_info.json")
        print(f"Verified {len(lengths)} shards for {sum(lengths):,} episodes", flush=True)


if __name__ == "__main__":
    main()
