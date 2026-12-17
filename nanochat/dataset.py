"""
The base/pretraining dataset is a set of parquet files.
This file contains utilities for:
- iterating over the parquet files and yielding documents from it
- download the files on demand if they are not on disk

For details of how the dataset was prepared, see `repackage_data_reference.py`.
"""

import os
import argparse
import threading
import time
import requests
import pyarrow.parquet as pq
from multiprocessing import Pool

from nanochat.common import get_base_dir

# -----------------------------------------------------------------------------
# The specifics of the current pretraining dataset

# The URL on the internet where the data is hosted and downloaded from on demand
# Override with NANOCHAT_DATA_URL to use a mirror, e.g.
#   NANOCHAT_DATA_URL=https://hf-mirror.com/datasets/karpathy/climbmix-400b-shuffle/resolve/main
BASE_URL = os.environ.get(
    "NANOCHAT_DATA_URL",
    "https://hf-mirror.com/datasets/karpathy/climbmix-400b-shuffle/resolve/main",
)
MAX_SHARD = 6542 # the last datashard is shard_06542.parquet
index_to_filename = lambda index: f"shard_{index:05d}.parquet" # format of the filenames
base_dir = get_base_dir()
DATA_DIR = os.path.join(base_dir, "base_data_climbmix")

# -----------------------------------------------------------------------------
# Optional DNS-over-HTTPS resolution
#
# On some networks the system resolver returns poisoned answers for
# huggingface.co, so the client dials an unrelated IP and the TLS handshake dies
# with "certificate is not valid for 'huggingface.co'". Set NANOCHAT_DOH to a
# DoH endpoint (e.g. https://1.1.1.1/dns-query) to resolve the download hosts in
# this process and bypass the system resolver.

DOH_URL = os.environ.get("NANOCHAT_DOH", "").strip()

def _install_doh_resolver(doh_url, hosts):
    import json
    import socket
    import urllib.parse
    import urllib.request

    orig_getaddrinfo = socket.getaddrinfo
    cache = {}

    def lookup(host):
        if host not in cache:
            url = f"{doh_url}?name={urllib.parse.quote(host)}&type=A"
            request = urllib.request.Request(url, headers={"accept": "application/dns-json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.load(response)
            ips = [a["data"] for a in payload.get("Answer", []) if a.get("type") == 1]
            if not ips:
                raise socket.gaierror(f"DoH returned no A record for {host}")
            cache[host] = ips
        return cache[host]

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if isinstance(host, str) and any(host == h or host.endswith("." + h) for h in hosts):
            addresses = []
            for ip in lookup(host):
                addresses.append((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, port)))
                addresses.append((socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP, "", (ip, port)))
            return addresses
        return orig_getaddrinfo(host, port, family, type, proto, flags)

    socket.getaddrinfo = getaddrinfo

if DOH_URL:
    import urllib.parse
    _doh_hosts = {urllib.parse.urlsplit(BASE_URL).hostname, "hf.co"}
    _install_doh_resolver(DOH_URL, _doh_hosts)

# -----------------------------------------------------------------------------
# These functions are useful utilities to other modules, can/should be imported

def list_parquet_files(data_dir=None, warn_on_legacy=False):
    """ Looks into a data dir and returns full paths to all parquet files. """
    data_dir = DATA_DIR if data_dir is None else data_dir

    # Legacy-supporting code due to the upgrade from FinewebEdu-100B to ClimbMix-400B
    # This code will eventually be deleted.
    if not os.path.exists(data_dir):
        if warn_on_legacy:
            print()
            print("=" * 80)
            print("  WARNING: DATASET UPGRADE REQUIRED")
            print("=" * 80)
            print()
            print(f"  Could not find: {data_dir}")
            print()
            print("  nanochat recently switched from FinewebEdu-100B to ClimbMix-400B.")
            print("  Everyone who does `git pull` as of March 4, 2026 is expected to see this message.")
            print("  To upgrade to the new ClimbMix-400B dataset, run these two commands:")
            print()
            print("    python -m nanochat.dataset -n 170     # download ~170 shards, enough for GPT-2, adjust as desired")
            print("    python -m scripts.tok_train           # re-train tokenizer on new ClimbMix data")
            print()
            print("  For now, falling back to your old FinewebEdu-100B dataset...")
            print("=" * 80)
            print()
        # attempt a fallback to the legacy data directory
        data_dir = os.path.join(base_dir, "base_data")

    parquet_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith('.parquet') and not f.endswith('.tmp')
    ])
    parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
    return parquet_paths

def parquets_iter_batched(split, start=0, step=1):
    """
    Iterate through the dataset, in batches of underlying row_groups for efficiency.
    - split can be "train" or "val". the last parquet file will be val.
    - start/step are useful for skipping rows in DDP. e.g. start=rank, step=world_size
    """
    assert split in ["train", "val"], "split must be 'train' or 'val'"
    parquet_paths = list_parquet_files()
    parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
    for filepath in parquet_paths:
        pf = pq.ParquetFile(filepath)
        for rg_idx in range(start, pf.num_row_groups, step):
            rg = pf.read_row_group(rg_idx)
            texts = rg.column('text').to_pylist()
            yield texts

# -----------------------------------------------------------------------------
def download_single_file(index):
    """ Downloads a single file index, resuming partial downloads on retry """

    # Construct the local filepath for this file and skip if it already exists
    filename = index_to_filename(index)
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        print(f"Skipping {filepath} (already exists)")
        return True

    # Construct the remote URL for this file
    url = f"{BASE_URL}/{filename}"
    temp_path = filepath + ".tmp"
    print(f"Downloading {filename}...")

    # Download with retries. Partial data is kept in .tmp and resumed with a
    # Range request, so a dropped connection costs one chunk, not the whole file.
    max_attempts = 10
    for attempt in range(1, max_attempts + 1):
        have = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            response = requests.get(url, stream=True, headers=headers, timeout=(30, 120))
            if have and response.status_code == 206:
                mode = "ab"  # resuming: append
                content_length = None
            else:
                response.raise_for_status()
                if have:
                    print(f"Server ignored resume for {filename}, restarting from 0")
                mode = "wb"  # fresh download
                content_length = response.headers.get("Content-Length")
            with open(temp_path, mode) as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1MB chunks
                    if chunk:
                        f.write(chunk)
            # Sanity check: did we get the full file?
            size = os.path.getsize(temp_path)
            if content_length is not None and size < int(content_length):
                raise IOError(f"incomplete download: {size}/{content_length} bytes")
            # Move temp file to final location
            os.replace(temp_path, filepath)
            print(f"Successfully downloaded {filename}")
            return True

        except (requests.RequestException, IOError) as e:
            have = os.path.getsize(temp_path) if os.path.exists(temp_path) else 0
            print(f"Attempt {attempt}/{max_attempts} failed for {filename}: {e}")
            print(f"  keeping {have} bytes, will resume from there")
            # Try a few times with exponential backoff: 2^attempt seconds (capped)
            if attempt < max_attempts:
                wait_time = min(2 ** attempt, 32)
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print(f"Failed to download {filename} after {max_attempts} attempts")
                return False

    return False


# -----------------------------------------------------------------------------
# Progress reporting

SHARD_BYTES_ESTIMATE = 92e6 # observed size of a ClimbMix shard (~92 MB)

def _dir_stats():
    """ (number of finished shards, total bytes including partial .tmp files) """
    done, total_bytes = 0, 0
    try:
        names = os.listdir(DATA_DIR)
    except FileNotFoundError:
        return 0, 0
    for name in names:
        if not (name.endswith(".parquet") or name.endswith(".tmp")):
            continue
        try:
            total_bytes += os.path.getsize(os.path.join(DATA_DIR, name))
        except OSError:
            continue
        if name.endswith(".parquet"):
            done += 1
    return done, total_bytes

def print_progress(total_shards, stop_event, interval=10.0):
    """ Print one progress line every `interval` seconds while downloads run """
    start_time, start_bytes = time.time(), _dir_stats()[1]
    expected = total_shards * SHARD_BYTES_ESTIMATE
    while not stop_event.wait(interval):
        done, size = _dir_stats()
        elapsed = time.time() - start_time
        rate = (size - start_bytes) / elapsed if elapsed > 0 else 0.0
        if rate > 0:
            eta = max(expected - size, 0.0) / rate
            eta_str = f"{int(eta // 3600)}h{int(eta % 3600 // 60):02d}m"
        else:
            eta_str = "?"
        print(
            f"[dataset] {done}/{total_shards} shards | {size / 1e9:.2f}/{expected / 1e9:.1f} GB "
            f"| {rate / 1e6:.2f} MB/s | ETA {eta_str}",
            flush=True,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download pretraining dataset shards")
    parser.add_argument("-n", "--num-files", type=int, default=-1, help="Number of train shards to download (default: -1), -1 = disable")
    parser.add_argument("-w", "--num-workers", type=int, default=4, help="Number of parallel download workers (default: 4)")
    args = parser.parse_args()

    # Prepare the output directory
    os.makedirs(DATA_DIR, exist_ok=True)

    # The way this works is that the user specifies the number of train shards to download via the -n flag.
    # In addition to that, the validation shard is *always* downloaded and is pinned to be the last shard.
    num_train_shards = MAX_SHARD if args.num_files == -1 else min(args.num_files, MAX_SHARD)
    ids_to_download = list(range(num_train_shards))
    ids_to_download.append(MAX_SHARD) # always download the validation shard

    # Download the shards
    print(f"Downloading {len(ids_to_download)} shards using {args.num_workers} workers...")
    print(f"Target directory: {DATA_DIR}")
    print()
    stop_progress = threading.Event()
    progress_thread = threading.Thread(
        target=print_progress, args=(len(ids_to_download), stop_progress), daemon=True
    )
    progress_thread.start()
    try:
        with Pool(processes=args.num_workers) as pool:
            results = pool.map(download_single_file, ids_to_download)
    finally:
        stop_progress.set()
        progress_thread.join(timeout=2)

    # Report results
    successful = sum(1 for success in results if success)
    print(f"Done! Downloaded: {successful}/{len(ids_to_download)} shards to {DATA_DIR}")
