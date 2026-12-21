"""Download and verify the pinned TREC 2023 snapshot. Requires curl 7.71+."""

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "SHA256SUMS"
NIST = "https://trec.nist.gov/data/trials/"
SNAPSHOT = "https://www.trec-cds.org/2023_data/"
SIZES = (386540401, 384658003, 392904165, 385041289, 361436281, 297803357)
ARCHIVES = {f"ClinicalTrials.2023-05-08.trials{i}.zip": n for i, n in enumerate(SIZES)}
CHUNK = 16 * 1024 * 1024


def checksums():
    result = {}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        result[name] = digest
    if set(result) != set(ARCHIVES) | {"topics2023.xml", "qrels2023.txt"}:
        raise ValueError("Incorrect TREC input manifest")
    return result


def verify(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Check the dataset version.")


def fetch(url, path, start=0, stop=None):
    if stop is not None and path.exists() and path.stat().st_size == stop - start:
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / path.name
        command = [
            "curl", "-q", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--connect-timeout", "30",
            "--speed-limit", "1024", "--speed-time", "90",
        ]
        if stop is None:
            subprocess.run(command + ["--retry", "4", "--retry-all-errors",
                                      "--output", str(part), url], check=True)
        else:
            if path.exists() and 0 < path.stat().st_size < stop - start:
                shutil.copyfile(path, part)
                start += part.stat().st_size
            fetch_range(command, url, part, start, stop)
        os.replace(part, path)


def fetch_range(command, url, part, start, stop):
    """Preserve received bytes after a connection fails mid-range."""
    fragment = part.with_suffix(".fragment")
    offset = start
    for attempt in range(8):
        try:
            subprocess.run(command + [
                "--range", f"{offset}-{stop - 1}", "--max-filesize", str(stop - offset),
                "--output", str(fragment), url,
            ], check=True)
        except subprocess.CalledProcessError as exc:
            if attempt == 7 or exc.returncode not in (5, 6, 7, 18, 22, 28, 35, 52, 55, 56, 92):
                raise
            time.sleep(min(2 ** attempt, 15))
        if fragment.exists():
            received = fragment.stat().st_size
            if received > stop - offset:
                raise ValueError("Range request returned too many bytes")
            with fragment.open("rb") as source, part.open("ab") as target:
                shutil.copyfileobj(source, target)
            fragment.unlink()
            offset += received
        if offset == stop:
            return
    raise ValueError(f"Incomplete transfer of bytes {start} to {stop - 1}")


def download(destination, expected, pool):
    if destination.exists():
        verify(destination, expected)
        print(f"Verified existing {destination.name}", flush=True)
        return
    name = destination.name
    print(f"Downloading {name}", flush=True)
    size = ARCHIVES.get(name)
    cache = destination.parent / f".{name}.parts"
    cache.mkdir(exist_ok=True)
    if size is None:
        fetch(NIST + name, cache / name)
    else:
        chunks = []
        for start in range(0, size, CHUNK):
            path = cache / str(start)
            future = pool.submit(fetch, SNAPSHOT + name, path, start, min(start + CHUNK, size))
            chunks.append((path, future))
        with (cache / name).open("wb") as merged:
            for path, future in chunks:
                future.result()
                with path.open("rb") as part:
                    shutil.copyfileobj(part, merged, length=1024 * 1024)
    try:
        verify(cache / name, expected)
    except ValueError:
        # Invalidate cached ranges so that a retry cannot reuse a bad chunk.
        if size is not None:
            for path, _ in chunks:
                path.unlink(missing_ok=True)
        (cache / name).unlink(missing_ok=True)
        raise
    os.replace(cache / name, destination)
    if size is not None:
        for path, _ in chunks:
            path.unlink()
    if not any(cache.iterdir()):
        cache.rmdir()
    print(f"Verified {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 25))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with ThreadPoolExecutor(max_workers=3) as files:
            jobs = [files.submit(download, args.output / name, digest, pool)
                    for name, digest in checksums().items()]
            for job in jobs:
                job.result()


if __name__ == "__main__":
    main()
