"""Prepare pinned SDRBench subvolumes and larger contiguous slabs."""

import argparse
import array
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote


HEADER = ("split", "dataset", "field", "dtype", "d0", "d1", "d2", "path")
MIRROR = "https://huggingface.co/datasets/sdrbench"
CHUNK_BYTES = 24 * 1024 * 1024


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def download_chunk(source, start, end, source_size, output, headers):
    url = f"{source}?download=true&falcons_range={start}-{end}"
    subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--location",
         "--retry", "2", "--retry-all-errors", "--connect-timeout", "12",
         "--max-time", "60",
         "--max-filesize", str(end - start + 1), "--range", f"{start}-{end}",
         "--dump-header", str(headers), "--output", str(output), url],
        check=True,
    )
    ranges = re.findall(
        r"(?im)^content-range: bytes (\d+)-(\d+)/(\d+)\s*$",
        headers.read_text(encoding="iso-8859-1"),
    )
    if not ranges or tuple(map(int, ranges[-1])) != (start, end, source_size):
        raise ValueError(f"{url}: unexpected Content-Range {ranges}")
    if output.stat().st_size != end - start + 1:
        raise ValueError(f"{url}: incomplete download")
    headers.unlink()


def download_range(source, start, end, source_size, output):
    partial = output.with_suffix(".assembling")
    headers = output.with_suffix(".headers")
    chunk = output.with_suffix(".chunk")
    with partial.open("wb") as assembled:
        for first in range(start, end + 1, CHUNK_BYTES):
            last = min(first + CHUNK_BYTES - 1, end)
            download_chunk(source, first, last, source_size, chunk, headers)
            with chunk.open("rb") as received:
                shutil.copyfileobj(received, assembled)
            chunk.unlink()
    partial.rename(output)


def write_volume(source, first_z, plane_shape, dtype_bytes, start, shape, output):
    z0, y0, x0 = start
    nz, ny, nx = shape
    height, width = plane_shape
    with source.open("rb") as inp, output.open("wb") as out:
        for z in range(z0 - first_z, z0 - first_z + nz):
            for y in range(y0, y0 + ny):
                inp.seek(((z * height + y) * width + x0) * dtype_bytes)
                row = inp.read(nx * dtype_bytes)
                if len(row) != nx * dtype_bytes:
                    raise ValueError(f"{source}: incomplete row")
                out.write(row)


def prepare(entry, output, full_cache):
    dataset = entry["dataset"]
    split = entry["split"]
    field = entry["field"]
    dtype = entry["dtype"]
    source_shape = entry["source_shape"]
    start = entry["start"]
    shape = entry["shape"]
    width = {"f32": 4, "f64": 8}[dtype]
    plane_bytes = math.prod(source_shape[1:]) * width
    tag = f"{dataset}-{field}-{split}"
    url = f"{MIRROR}/{dataset}/resolve/{entry['revision']}/{quote(entry['source_path'])}"
    first_z = start[0]
    last_z = max(start[0] + shape[0], first_z + entry["large_planes"])
    cached = full_cache / Path(entry["source_path"]).name if full_cache else None
    if cached and cached.is_file():
        if digest(cached) != entry["source_sha256"]:
            raise ValueError(f"{cached}: source SHA-256 mismatch")
        source = cached
        source_first_z = 0
    else:
        source = output / f"{tag}.planes"
        if not source.is_file():
            download_range(url, first_z * plane_bytes, last_z * plane_bytes - 1,
                           math.prod(source_shape) * width, source)
        if source.stat().st_size != (last_z - first_z) * plane_bytes:
            raise ValueError(f"{source}: incorrect slab size")
        source_first_z = first_z

    small = output / f"{tag}.{dtype}"
    write_volume(source, source_first_z, source_shape[1:], width, start, shape, small)
    values = array.array({"f32": "f", "f64": "d"}[dtype])
    with small.open("rb") as inp:
        values.fromfile(inp, math.prod(shape))
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values) or min(values) == max(values):
        raise ValueError(f"{small}: expected nonconstant finite data")
    quick_row = (split, dataset, field, dtype, *shape, str(small))
    metadata = {"url": url, "small_sha256": digest(small)}
    large_row = None
    if entry["large_planes"]:
        large_shape = [entry["large_planes"], *source_shape[1:]]
        large = output / f"{tag}.large.{dtype}"
        write_volume(source, source_first_z, source_shape[1:], width,
                     (first_z, 0, 0), large_shape, large)
        large_row = (split, dataset, field, dtype, *large_shape, str(large))
        metadata["large_sha256"] = digest(large)
    for name, value in metadata.items():
        if entry.get(name, value) != value:
            raise ValueError(f"{tag}: {name} mismatch")
    print(f"{tag} {shape}, range [{min(values):.7g}, {max(values):.7g}]", flush=True)
    return quick_row, large_row, {**entry, **metadata}


def write_manifest(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path, help="JSON manifest of pinned input sources")
    parser.add_argument("output", type=Path, help="Data and generated TSV manifests")
    parser.add_argument("--full-cache", type=Path, help="Optional cache of complete fields")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    entries = json.loads(args.lock.read_text())
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [pool.submit(prepare, entry, output, args.full_cache) for entry in entries]
        rows = [task.result() for task in tasks]
    write_manifest(output / "manifest.tsv", (row[0] for row in rows))
    write_manifest(output / "large.tsv", (row[1] for row in rows if row[1] is not None))
    (output / "provenance.json").write_text(
        json.dumps([row[2] for row in rows], indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
