"""Download only the verified VGGT-Omega 416 reproduction checkpoint.

The public ModelScope mirror is accessed without a token. Interrupted downloads
remain as .partial files and resume with HTTP Range. A full published SHA256
check is required before the checkpoint receives its final filename.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request


MODEL_ID = "facebook/VGGT-Omega"
REVISION = "40b83ae0801ec4f55144a23cc85fda35c1915881"
FILENAME = "vggt_omega_1b_416_reproduce.pt"
EXPECTED_SIZE = 4576703488
EXPECTED_SHA256 = "e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896"
SOURCE_URL = f"https://www.modelscope.cn/models/{MODEL_ID}/resolve/{REVISION}/{FILENAME}"
LICENSE_URL = f"https://www.modelscope.cn/api/v1/models/{MODEL_ID}/repo?Revision={REVISION}&FilePath=LICENSE.txt"
LICENSE_SIZE = 11720
LICENSE_SHA256 = "27696e51930daf5d24222e2d9d65339f529153e853de0e2eb457133a1a6f5239"
LICENSE_FILENAME = "VGGT-Omega_LICENSE.txt"
CHUNK_SIZE = 4 * 1024 * 1024


class IntegrityError(ValueError):
    """Published checkpoint identity does not match the downloaded bytes."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(CHUNK_SIZE):
            digest.update(data)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


def ensure_license(directory, timeout=30, max_attempts=3):
    """Keep the original published license beside the checkpoint."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / LICENSE_FILENAME
    if target.exists():
        if target.stat().st_size != LICENSE_SIZE or sha256_file(target) != LICENSE_SHA256:
            raise IntegrityError(f"Existing license differs from the published file: {target}")
        return target
    for attempt in range(1, max_attempts + 1):
        try:
            request = urllib.request.Request(LICENSE_URL, headers={"Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read(LICENSE_SIZE + 1)
            if len(body) != LICENSE_SIZE or hashlib.sha256(body).hexdigest() != LICENSE_SHA256:
                raise IntegrityError("ModelScope license does not match its published SHA256")
            temporary = target.with_name(target.name + ".partial")
            temporary.write_bytes(body)
            temporary.replace(target)
            return target
        except (urllib.error.URLError, OSError, TimeoutError):
            if attempt == max_attempts:
                raise
            time.sleep(min(2 ** (attempt - 1), 10))


def download(output, *, source_url=SOURCE_URL, expected_size=EXPECTED_SIZE,
             expected_sha256=EXPECTED_SHA256, revision=REVISION, timeout=30,
             max_attempts=3, progress_interval=30):
    """Resume one checkpoint and return its verified path; never load its pickle.

    Keyword identity/URL overrides are available for local HTTP fixture tests.
    The CLI deliberately exposes only the fixed, published checkpoint identity.
    max_attempts counts the initial request as well as retries.
    """
    output = Path(output).expanduser().resolve()
    if max_attempts < 1 or timeout <= 0 or expected_size <= 0:
        raise ValueError("Invalid download retry, timeout or size setting")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    manifest_path = output.with_name(output.name + ".download.json")
    manifest = {
        "schema": 1, "model_id": MODEL_ID, "source_url": source_url,
        "revision": revision, "filename": output.name, "checkpoint_role": "416 reproduction",
        "input_image_resolution": 416, "expected_bytes": expected_size,
        "expected_sha256": expected_sha256, "output": str(output),
        "partial_path": str(partial), "status": "starting", "attempts": [],
        "download_started_utc": utc_now(), "authentication": "public request; no token used or stored",
        "license": {"name": "FAIR Noncommercial Research License", "url": LICENSE_URL,
                    "expected_sha256": LICENSE_SHA256,
                    "local_path": str(output.parent / LICENSE_FILENAME)},
    }
    write_json(manifest_path, manifest)
    try:
        if output.exists():
            actual = sha256_file(output)
            manifest.update(actual_bytes=output.stat().st_size, actual_sha256=actual)
            if output.stat().st_size != expected_size or actual != expected_sha256:
                raise IntegrityError("Existing final checkpoint has the wrong size or SHA256; refusing overwrite")
            manifest.update(status="complete", existing_file_verified=True, completed_utc=utc_now())
            write_json(manifest_path, manifest)
            print(f"Verified existing checkpoint: {output}", flush=True)
            return output
        if partial.exists() and partial.stat().st_size > expected_size:
            raise IntegrityError("Partial file exceeds the published checkpoint size; refusing overwrite")
        remaining = expected_size - (partial.stat().st_size if partial.exists() else 0)
        if shutil.disk_usage(output.parent).free < remaining:
            raise OSError("Not enough free disk space for the remaining checkpoint bytes")
        last_progress = time.monotonic()
        for attempt in range(1, max_attempts + 1):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == expected_size:
                break
            record = {"number": attempt, "resume_offset": offset, "started_utc": utc_now()}
            manifest["attempts"].append(record)
            manifest.update(status="downloading", current_bytes=offset)
            write_json(manifest_path, manifest)
            headers = {"Accept-Encoding": "identity", "User-Agent": "AIAA3201-Part1/0.1"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(source_url, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    status = response.status
                    record["http_status"] = status
                    mode = "ab" if offset else "wb"
                    if status == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if not match:
                            raise IntegrityError("Missing or invalid Content-Range")
                        start, end, total = map(int, match.groups())
                        if start != offset or total != expected_size or end < start or end >= total:
                            raise IntegrityError("Server Range does not match the requested offset or published size")
                    elif status == 200:
                        length = response.headers.get("Content-Length")
                        if length is not None and int(length) != expected_size:
                            raise IntegrityError("Full response size differs from the published checkpoint")
                        if offset:
                            # Never append a full response to an existing partial download.
                            record["range_ignored_restart"] = True
                            mode, offset = "wb", 0
                            print("Server ignored Range; restarting the partial file safely.", flush=True)
                    else:
                        raise IntegrityError(f"Unexpected HTTP status: {status}")
                    record["write_offset"] = offset
                    write_json(manifest_path, manifest)
                    with partial.open(mode) as target:
                        while block := response.read(CHUNK_SIZE):
                            if target.tell() + len(block) > expected_size:
                                raise IntegrityError("Server sent more bytes than the published checkpoint size")
                            target.write(block)
                            now = time.monotonic()
                            if now - last_progress >= progress_interval:
                                target.flush()
                                count = target.tell()
                                manifest["current_bytes"] = count
                                write_json(manifest_path, manifest)
                                print(f"{output.name}: {count / 2**20:.1f} / {expected_size / 2**20:.1f} MiB", flush=True)
                                last_progress = now
                if partial.stat().st_size != expected_size:
                    raise OSError("Transfer ended before the complete checkpoint was received")
                record.update(status="downloaded", completed_utc=utc_now())
                break
            except IntegrityError:
                raise
            except (urllib.error.URLError, OSError, TimeoutError, http.client.IncompleteRead) as exc:
                record.update(status="retryable_failure", error_type=type(exc).__name__, completed_utc=utc_now())
                manifest["current_bytes"] = partial.stat().st_size if partial.exists() else 0
                write_json(manifest_path, manifest)
                if attempt == max_attempts:
                    raise
                delay = min(2 ** (attempt - 1), 10)
                print(f"Download interrupted ({type(exc).__name__}); resume attempt {attempt + 1} in {delay}s.", flush=True)
                time.sleep(delay)
        manifest.update(status="verifying", actual_bytes=partial.stat().st_size)
        write_json(manifest_path, manifest)
        actual = sha256_file(partial)
        manifest["actual_sha256"] = actual
        if partial.stat().st_size != expected_size or actual != expected_sha256:
            raise IntegrityError("Downloaded checkpoint SHA256/size mismatch; .partial retained for diagnosis")
        if output.exists():
            raise FileExistsError("Final path appeared during download; refusing overwrite")
        partial.replace(output)
        manifest.update(status="complete", completed_utc=utc_now())
        write_json(manifest_path, manifest)
        print(f"Verified checkpoint: {output} | SHA256 {actual}", flush=True)
        return output
    except BaseException as exc:
        manifest.update(status="integrity_failed" if isinstance(exc, IntegrityError) else "failed",
                        error_type=type(exc).__name__, failed_utc=utc_now())
        manifest["current_bytes"] = partial.stat().st_size if partial.exists() else 0
        write_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Personal checkpoint destination; only the 416 reproduction file is downloaded")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-attempts", type=int, default=3)
    args = parser.parse_args()
    if args.output.name != FILENAME:
        parser.error(f"--output filename must be {FILENAME}")
    ensure_license(args.output.expanduser().resolve().parent, args.timeout, args.max_attempts)
    download(args.output, timeout=args.timeout, max_attempts=args.max_attempts)


if __name__ == "__main__":
    main()
