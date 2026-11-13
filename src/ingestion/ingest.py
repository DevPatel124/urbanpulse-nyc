"""Download the raw TLC artifacts for UrbanPulse NYC and prove their integrity.

Fetches the 36 monthly 2025 trip files (Yellow, Green, HVFHV) and the two Taxi
Zone artifacts into ``data/raw/{service}/``, byte for byte.

Guarantees:
  * Bodies are streamed to disk, so memory use stays flat for any file size.
  * Transient failures back off exponentially, and a dropped connection resumes
    with an HTTP Range request. ``If-Range`` stops two different upstream
    versions from being spliced together.
  * A file only appears at its final path after its size and structure pass
    and its SHA-256 is computed, so later stages never see a partial download.
  * Re-running is safe: finished files are skipped, partial ones resume.

Evidence written to ``data/raw/``:
  * ``_manifest.json``: URL, size, SHA-256, rows, ETag and time for each file
  * ``SHA256SUMS``: check independently with ``shasum -a 256 -c SHA256SUMS``
  * ``_ingest.log``: full run log

TLC publishes no checksums. The SHA-256 therefore pins the bytes received so
later corruption or an upstream re-publish is detectable; it cannot prove those
bytes match TLC's origin. Content-Length, the Parquet footer and row counts
against the Week 1 baseline cover that gap.

Run from the repository root:
    python -m src.ingestion.ingest --dry-run
    python -m src.ingestion.ingest --months 1
    python -m src.ingestion.ingest
    python -m src.ingestion.ingest --verify-only
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import os
import random
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import duckdb
import requests

from src.utils.config import TLC_BASE_URL, ZONE_LOOKUP_URL, ZONE_SHAPEFILE_URL

log = logging.getLogger("urbanpulse.ingest")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"

YEAR = 2025
SERVICE_PREFIXES = {
    "yellow": "yellow_tripdata",
    "green": "green_tripdata",
    "hvfhv": "fhvhv_tripdata",
}
ZONE_SERVICE = "zones"
KIND_BY_SUFFIX = {".parquet": "parquet", ".csv": "csv", ".zip": "zip"}

# Week 1 verified baseline. A mismatch warns rather than fails, because TLC
# can legitimately revise published files.
BASELINE_JANUARY_ROWS = {
    "yellow": 3_475_226,
    "green": 48_326,
    "hvfhv": 20_405_666,
}
BASELINE_ANNUAL_ROWS = {
    "yellow": 48_722_602,
    "green": 591_375,
    "hvfhv": 243_589_684,
}
BASELINE_ZONE_ROWS = 265

USER_AGENT = "urbanpulse-nyc-ingest/1.0"
CHUNK_BYTES = 1024 * 1024
PROGRESS_EVERY_BYTES = 100 * 1024 * 1024
MAX_INTEGRITY_FAILURES = 2
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
RETRYABLE_EXCEPTIONS = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ContentDecodingError,
)
REQUIRED_SHAPEFILE_PARTS = {".shp", ".shx", ".dbf"}


class DownloadError(Exception):
    """Base class for an artifact that could not be ingested."""


class RetryableError(DownloadError):
    """A failure worth retrying, optionally with a server-requested delay."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class PermanentError(DownloadError):
    """A failure that retrying cannot fix, such as HTTP 403 or 404."""


class IntegrityError(DownloadError):
    """The body arrived but is not a structurally valid artifact."""


class Interrupted(DownloadError):
    """The run was cancelled. Partial data is kept for resuming."""


@dataclass(frozen=True)
class Artifact:
    service: str
    url: str
    filename: str
    kind: str
    month: int | None = None

    @property
    def rel_path(self) -> str:
        return f"{self.service}/{self.filename}"


@dataclass(frozen=True)
class RunConfig:
    raw_dir: Path = DEFAULT_RAW_DIR
    max_retries: int = 8
    backoff_base: float = 1.0
    backoff_cap: float = 60.0
    timeout: tuple[float, float] = (10.0, 60.0)
    force: bool = False


@dataclass
class Result:
    artifact: Artifact
    status: str
    entry: dict = field(default_factory=dict)
    detail: str = ""


def trip_data_base() -> str:
    """Return the trip-data root whether or not config includes the path."""
    base = TLC_BASE_URL.rstrip("/")
    return base if base.endswith("/trip-data") else f"{base}/trip-data"


def _zone_artifact(url: str) -> Artifact:
    filename = PurePosixPath(urlsplit(url).path).name
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in KIND_BY_SUFFIX:
        raise ValueError(f"Unsupported zone artifact type: {url}")
    return Artifact(ZONE_SERVICE, url, filename, KIND_BY_SUFFIX[suffix])


def build_artifacts(
    services: list[str] | None = None,
    months: list[int] | None = None,
    include_zones: bool = True,
) -> list[Artifact]:
    """Build the requested download plan, smallest services first."""
    base = trip_data_base()
    artifacts = []
    if include_zones:
        artifacts += [
            _zone_artifact(ZONE_LOOKUP_URL),
            _zone_artifact(ZONE_SHAPEFILE_URL),
        ]
    wanted = services or ["green", "yellow", "hvfhv"]
    for service in sorted(wanted, key=["green", "yellow", "hvfhv"].index):
        for month in sorted(set(months or range(1, 13))):
            name = f"{SERVICE_PREFIXES[service]}_{YEAR}-{month:02d}.parquet"
            artifacts.append(
                Artifact(service, f"{base}/{name}", name, "parquet", month)
            )
    return artifacts


class Manifest:
    """Thread-safe provenance record, rewritten atomically on every change."""

    def __init__(self, raw_dir: Path):
        self.path = raw_dir / "_manifest.json"
        self.sums_path = raw_dir / "SHA256SUMS"
        self._lock = threading.Lock()
        self.entries: dict[str, dict] = {}
        if self.path.exists():
            self.entries = json.loads(self.path.read_text())["artifacts"]

    def get(self, rel_path: str) -> dict | None:
        return self.entries.get(rel_path)

    def record(self, rel_path: str, entry: dict) -> None:
        with self._lock:
            self.entries[rel_path] = entry
            ordered = dict(sorted(self.entries.items()))
            payload = {"schema_version": 1, "artifacts": ordered}
            _atomic_write(self.path, json.dumps(payload, indent=2) + "\n")
            sums = "".join(
                f"{item['sha256']}  {rel}\n" for rel, item in ordered.items()
            )
            _atomic_write(self.sums_path, sums)


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def validate_payload(path: Path, kind: str) -> int | None:
    """Check the file's structure and return its row count when it has one."""
    if kind == "parquet":
        return _validate_parquet(path)
    if kind == "csv":
        return _validate_zone_csv(path)
    if kind == "zip":
        _validate_shapefile_zip(path)
        return None
    raise ValueError(f"Unknown artifact kind: {kind}")


def _validate_parquet(path: Path) -> int:
    size = path.stat().st_size
    if size < 12:
        raise IntegrityError(f"too small to be Parquet ({size} bytes)")
    with path.open("rb") as handle:
        head = handle.read(4)
        handle.seek(-4, os.SEEK_END)
        tail = handle.read(4)
    if head != b"PAR1" or tail != b"PAR1":
        raise IntegrityError("missing PAR1 magic bytes")
    quoted = str(path).replace("'", "''")
    query = f"SELECT num_rows FROM parquet_file_metadata('{quoted}')"
    try:
        with duckdb.connect(":memory:") as con:
            rows = con.sql(query).fetchall()
    except duckdb.Error as exc:
        raise IntegrityError(f"unreadable Parquet footer: {exc}") from exc
    if not rows or rows[0][0] <= 0:
        raise IntegrityError("Parquet footer reports no rows")
    return int(rows[0][0])


def _validate_zone_csv(path: Path) -> int:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if "LocationID" not in (reader.fieldnames or []):
                raise IntegrityError("zone lookup has no LocationID column")
            rows = sum(1 for _ in reader)
    except (UnicodeError, csv.Error) as exc:
        raise IntegrityError(f"unreadable zone lookup: {exc}") from exc
    if rows == 0:
        raise IntegrityError("zone lookup has no rows")
    return rows


def _validate_shapefile_zip(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as archive:
            corrupt = archive.testzip()
            names = archive.namelist()
    except zipfile.BadZipFile as exc:
        raise IntegrityError(f"invalid zip archive: {exc}") from exc
    if corrupt:
        raise IntegrityError(f"corrupt member in zip archive: {corrupt}")
    suffixes = {PurePosixPath(name).suffix.lower() for name in names}
    missing = REQUIRED_SHAPEFILE_PARTS - suffixes
    if missing:
        raise IntegrityError(f"shapefile zip is missing {sorted(missing)}")


def _part_paths(dest: Path) -> tuple[Path, Path]:
    return (
        dest.with_name(f"{dest.name}.part"),
        dest.with_name(f"{dest.name}.part.json"),
    )


def _discard_partial(part: Path, meta_path: Path) -> None:
    part.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def _resume_state(part: Path, meta_path: Path) -> tuple[int, dict]:
    """Return a resumable (offset, validators) pair, or start clean."""
    if part.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
        except json.JSONDecodeError:
            meta = {}
        etag = meta.get("etag") or ""
        size = part.stat().st_size
        # If-Range requires a strong validator, so weak ETags cannot resume.
        if size > 0 and etag and not etag.startswith("W/"):
            return size, meta
    _discard_partial(part, meta_path)
    return 0, {}


def _parse_content_range(value: str | None) -> tuple[int | None, int | None]:
    """Parse ``bytes a-b/total`` or ``bytes */total`` into (start, total)."""
    if not value or not value.startswith("bytes "):
        return None, None
    span, _, total = value[len("bytes "):].partition("/")
    start = None if span == "*" else span.split("-")[0]
    return (
        int(start) if start and start.isdigit() else None,
        int(total) if total.isdigit() else None,
    )


def _retry_after_seconds(response: requests.Response) -> float | None:
    value = response.headers.get("Retry-After", "")
    return float(value) if value.isdigit() else None


def _fetch_once(
    artifact: Artifact,
    part: Path,
    meta_path: Path,
    session: requests.Session,
    config: RunConfig,
    stop: threading.Event,
) -> dict:
    """Make one HTTP attempt, leaving the complete body in ``part``."""
    offset, meta = _resume_state(part, meta_path)
    # Identity encoding keeps the bytes and Content-Length exact.
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        headers["If-Range"] = meta["etag"]
        log.info("%s: resuming at byte %d", artifact.filename, offset)

    with session.get(
        artifact.url, headers=headers, stream=True, timeout=config.timeout
    ) as response:
        status = response.status_code
        if status == 416:
            _, total = _parse_content_range(
                response.headers.get("Content-Range")
            )
            if total == offset:
                return meta
            _discard_partial(part, meta_path)
            raise RetryableError("HTTP 416: partial file was invalid")
        if status in RETRYABLE_STATUS:
            raise RetryableError(
                f"HTTP {status}", _retry_after_seconds(response)
            )
        if status not in (200, 206):
            raise PermanentError(f"HTTP {status} for {artifact.url}")

        if status == 206:
            start, total = _parse_content_range(
                response.headers.get("Content-Range")
            )
            if start != offset:
                _discard_partial(part, meta_path)
                raise RetryableError(
                    f"server resumed at {start}, expected {offset}"
                )
            mode = "ab"
        else:
            # Full body: a first attempt, or If-Range saw a changed upstream.
            if offset:
                log.warning(
                    "%s: upstream changed or ignored Range; restarting",
                    artifact.filename,
                )
            offset = 0
            mode = "wb"
            length = response.headers.get("Content-Length", "")
            total = int(length) if length.isdigit() else None
            meta = {
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
            _atomic_write(meta_path, json.dumps(meta))

        written = offset
        next_report = written + PROGRESS_EVERY_BYTES
        with part.open(mode) as handle:
            for chunk in response.iter_content(CHUNK_BYTES):
                if stop.is_set():
                    raise Interrupted("cancelled; partial file kept")
                handle.write(chunk)
                written += len(chunk)
                if written >= next_report:
                    next_report += PROGRESS_EVERY_BYTES
                    log.info(
                        "%s: %s of %s",
                        artifact.filename,
                        _format_size(written),
                        _format_size(total),
                    )
            handle.flush()
            os.fsync(handle.fileno())

    size = part.stat().st_size
    if total is not None and size != total:
        raise RetryableError(f"short body: {size} of {total} bytes")
    return meta


def _backoff_delay(
    attempt: int, config: RunConfig, retry_after: float | None
) -> float:
    """Exponential backoff with equal jitter, honoring Retry-After."""
    ceiling = min(config.backoff_cap, config.backoff_base * 2**attempt)
    delay = ceiling / 2 + random.uniform(0, ceiling / 2)
    if retry_after is not None:
        delay = max(delay, min(retry_after, config.backoff_cap))
    return delay


def download(
    artifact: Artifact,
    part: Path,
    meta_path: Path,
    config: RunConfig,
    stop: threading.Event,
) -> tuple[dict, int | None]:
    """Fetch and validate an artifact, retrying transient failures."""
    integrity_failures = 0
    reason: object = "no attempt made"
    with requests.Session() as session:
        session.headers["User-Agent"] = USER_AGENT
        for attempt in range(config.max_retries + 1):
            if stop.is_set():
                raise Interrupted("cancelled before attempt")
            retry_after = None
            try:
                meta = _fetch_once(
                    artifact, part, meta_path, session, config, stop
                )
                return meta, validate_payload(part, artifact.kind)
            except IntegrityError as exc:
                _discard_partial(part, meta_path)
                integrity_failures += 1
                if integrity_failures >= MAX_INTEGRITY_FAILURES:
                    raise PermanentError(
                        f"invalid payload {integrity_failures} times: {exc}"
                    ) from exc
                reason = exc
            except RetryableError as exc:
                reason = exc
                retry_after = exc.retry_after
            except RETRYABLE_EXCEPTIONS as exc:
                reason = exc
            if attempt == config.max_retries:
                break
            delay = _backoff_delay(attempt, config, retry_after)
            log.warning(
                "%s: attempt %d/%d failed (%s); retrying in %.1fs",
                artifact.filename,
                attempt + 1,
                config.max_retries + 1,
                reason,
                delay,
            )
            stop.wait(delay)
    raise PermanentError(
        f"gave up after {config.max_retries + 1} attempts: {reason}"
    )


def ingest_artifact(
    artifact: Artifact,
    config: RunConfig,
    manifest: Manifest,
    stop: threading.Event,
) -> Result:
    dest = config.raw_dir / artifact.rel_path
    part, meta_path = _part_paths(dest)
    entry = manifest.get(artifact.rel_path)

    if dest.exists() and not config.force:
        if entry is None:
            # A crash after the rename, or a file placed by hand.
            rows = validate_payload(dest, artifact.kind)
            entry = _make_entry(artifact, dest, rows, {}, "adopted")
            manifest.record(artifact.rel_path, entry)
            return Result(artifact, "adopted", entry)
        if dest.stat().st_size == entry["size_bytes"]:
            return Result(artifact, "cached", entry)
        raise PermanentError(
            "raw file size differs from the manifest; investigate it or "
            "re-download with --force"
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    if config.force:
        _discard_partial(part, meta_path)
    started = time.monotonic()
    meta, rows = download(artifact, part, meta_path, config, stop)
    entry = _make_entry(artifact, part, rows, meta, "downloaded")
    os.replace(part, dest)
    meta_path.unlink(missing_ok=True)
    manifest.record(artifact.rel_path, entry)
    log.info(
        "%s: %s in %.1fs sha256=%s",
        artifact.filename,
        _format_size(entry["size_bytes"]),
        time.monotonic() - started,
        entry["sha256"],
    )
    return Result(artifact, "downloaded", entry)


def _make_entry(
    artifact: Artifact,
    path: Path,
    rows: int | None,
    meta: dict,
    source: str,
) -> dict:
    return {
        "service": artifact.service,
        "url": artifact.url,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": rows,
        "etag": meta.get("etag"),
        "last_modified": meta.get("last_modified"),
        "source": source,
        "recorded_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


def verify_artifact(
    artifact: Artifact, config: RunConfig, manifest: Manifest
) -> Result:
    """Re-hash a local file and compare it with its manifest entry."""
    dest = config.raw_dir / artifact.rel_path
    entry = manifest.get(artifact.rel_path)
    if entry is None:
        return Result(artifact, "failed", detail="not in manifest")
    if not dest.exists():
        return Result(artifact, "failed", entry, "file is missing")
    actual = sha256_file(dest)
    if actual != entry["sha256"]:
        return Result(
            artifact,
            "failed",
            entry,
            f"sha256 mismatch: {actual} != {entry['sha256']}",
        )
    return Result(artifact, "verified", entry)


def reconcile_with_baseline(manifest: Manifest) -> list[str]:
    """Compare recorded row counts with Week 1 and return any differences."""
    differences = []

    def compare(label: str, actual: int, expected: int) -> None:
        if actual == expected:
            log.info("Baseline OK: %s = %s rows", label, f"{actual:,}")
        else:
            differences.append(
                f"{label}: {actual:,} rows, Week 1 baseline {expected:,}"
            )

    for service, prefix in SERVICE_PREFIXES.items():
        counts = {}
        for month in range(1, 13):
            rel = f"{service}/{prefix}_{YEAR}-{month:02d}.parquet"
            entry = manifest.get(rel)
            if entry:
                counts[month] = entry["rows"]
        if 1 in counts:
            compare(
                f"{service} Jan {YEAR}",
                counts[1],
                BASELINE_JANUARY_ROWS[service],
            )
        if len(counts) == 12:
            compare(
                f"{service} {YEAR}",
                sum(counts.values()),
                BASELINE_ANNUAL_ROWS[service],
            )
    for rel, entry in manifest.entries.items():
        if rel.startswith(f"{ZONE_SERVICE}/") and rel.endswith(".csv"):
            compare("zone lookup", entry["rows"], BASELINE_ZONE_ROWS)
    return differences


def _format_size(size: int | None) -> str:
    if size is None:
        return "unknown size"
    return f"{size / 1024 ** 2:,.1f} MiB"


def _configure_logging(log_path: Path | None) -> list[logging.Handler]:
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"
    )
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_path is not None:
        handlers.append(logging.FileHandler(log_path))
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for handler in handlers:
        handler.setFormatter(formatter)
        log.addHandler(handler)
    return handlers


def _run_all(
    artifacts: list[Artifact],
    config: RunConfig,
    manifest: Manifest,
    workers: int,
    verify_only: bool,
) -> tuple[list[Result], bool]:
    stop = threading.Event()

    def work(artifact: Artifact) -> Result:
        try:
            if verify_only:
                return verify_artifact(artifact, config, manifest)
            return ingest_artifact(artifact, config, manifest, stop)
        except Interrupted as exc:
            return Result(artifact, "interrupted", detail=str(exc))
        except DownloadError as exc:
            return Result(artifact, "failed", detail=str(exc))
        except Exception as exc:
            log.exception("%s: unexpected failure", artifact.filename)
            return Result(artifact, "failed", detail=repr(exc))

    results = []
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = [pool.submit(work, artifact) for artifact in artifacts]
    try:
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if result.status == "failed":
                log.error(
                    "%s: FAILED: %s", result.artifact.filename, result.detail
                )
    except KeyboardInterrupt:
        log.warning("Interrupted: finishing up; partial files are kept")
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        return results, True
    pool.shutdown()
    return results, False


def _log_summary(results: list[Result], manifest: Manifest) -> None:
    log.info("%-8s %-12s %12s %14s", "service", "status", "size", "rows")
    tally: dict[tuple[str, str], list[int]] = {}
    for result in results:
        key = (result.artifact.service, result.status)
        totals = tally.setdefault(key, [0, 0, 0])
        totals[0] += 1
        totals[1] += result.entry.get("size_bytes") or 0
        totals[2] += result.entry.get("rows") or 0
    for (service, status), (count, size, rows) in sorted(tally.items()):
        log.info(
            "%-8s %-12s %12s %14s",
            service,
            f"{count} {status}",
            _format_size(size),
            f"{rows:,}",
        )
    log.info("Manifest: %s", manifest.path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingestion.ingest",
        description="Download and verify raw TLC data for UrbanPulse NYC.",
    )
    parser.add_argument(
        "--services", nargs="+", choices=sorted(SERVICE_PREFIXES),
        help="trip services to fetch (default: all three)",
    )
    parser.add_argument(
        "--months", nargs="+", type=int, choices=range(1, 13),
        metavar="MONTH", help="months 1-12 to fetch (default: all twelve)",
    )
    parser.add_argument(
        "--no-zones", action="store_true", help="skip the Taxi Zone files",
    )
    parser.add_argument(
        "--workers", type=int, default=4,
        help="parallel downloads (default: 4)",
    )
    parser.add_argument(
        "--max-retries", type=int, default=8,
        help="retries per file after the first attempt (default: 8)",
    )
    parser.add_argument(
        "--min-free-gb", type=float, default=10.0,
        help="refuse to start below this much free disk (default: 10)",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
        help="output root (default: data/raw)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="download again even if a verified copy exists",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="re-hash local files against the manifest; no network",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="print the plan and exit; no network or file changes",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    artifacts = build_artifacts(args.services, args.months, not args.no_zones)

    if args.dry_run:
        for artifact in artifacts:
            print(f"{artifact.rel_path:<48} {artifact.url}")
        print(f"{len(artifacts)} artifacts -> {args.raw_dir}")
        return 0

    raw_dir = args.raw_dir.resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    handlers = _configure_logging(raw_dir / "_ingest.log")
    try:
        with (raw_dir / ".ingest.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                log.error("Another ingest run is using %s", raw_dir)
                return 2
            return _execute(args, artifacts, raw_dir)
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


def _execute(
    args: argparse.Namespace, artifacts: list[Artifact], raw_dir: Path
) -> int:
    if not args.verify_only:
        free_gb = shutil.disk_usage(raw_dir).free / 1024 ** 3
        if free_gb < args.min_free_gb:
            log.error(
                "Only %.1f GiB free; --min-free-gb is %.1f",
                free_gb,
                args.min_free_gb,
            )
            return 2

    config = RunConfig(
        raw_dir=raw_dir, max_retries=args.max_retries, force=args.force
    )
    manifest = Manifest(raw_dir)
    mode = "Verifying" if args.verify_only else "Ingesting"
    log.info(
        "%s %d artifacts with %d workers", mode, len(artifacts), args.workers
    )
    results, interrupted = _run_all(
        artifacts, config, manifest, args.workers, args.verify_only
    )
    _log_summary(results, manifest)
    if interrupted:
        log.warning("Stopped early. Run the same command again to resume.")
        return 130

    differences = reconcile_with_baseline(manifest)
    for difference in differences:
        log.warning("Baseline difference: %s", difference)

    failed = [r for r in results if r.status == "failed"]
    if failed:
        log.error("%d of %d artifacts failed", len(failed), len(results))
        return 1
    log.info("All %d artifacts OK", len(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
