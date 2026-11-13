"""Offline tests for src/ingestion/ingest.py using a fault-injecting server."""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import duckdb
import pytest

from src.ingestion import ingest
from src.ingestion.ingest import Artifact, Manifest, RunConfig


class FaultServer:
    """Serve files, consuming one scripted fault per request for each path.

    Fault values: an int status code, ``"drop:N"`` to cut the connection after
    N body bytes, or None for normal service. Supports Range and If-Range.
    """

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}
        self.faults: dict[str, list] = {}
        self.requests: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                server.handle(self)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, daemon=True
        )
        self.thread.start()

    def add(self, path: str, body: bytes, etag: str = '"v1"') -> str:
        self.files[path] = body
        self.etags[path] = etag
        return f"{self.base}{path}"

    def calls(self, path: str) -> list[dict]:
        return [r for r in self.requests if r["path"] == path]

    def handle(self, handler: BaseHTTPRequestHandler) -> None:
        path = handler.path
        range_header = handler.headers.get("Range")
        if_range = handler.headers.get("If-Range")
        self.requests.append({
            "path": path,
            "range": range_header,
            "if_range": if_range,
            "accept_encoding": handler.headers.get("Accept-Encoding"),
            "user_agent": handler.headers.get("User-Agent"),
        })
        queue = self.faults.get(path) or []
        fault = queue.pop(0) if queue else None

        if isinstance(fault, int):
            handler.send_response(fault)
            if fault == 503:
                handler.send_header("Retry-After", "0")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        if path not in self.files:
            handler.send_response(404)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return

        body = self.files[path]
        etag = self.etags[path]
        start = 0
        status = 200
        if range_header and (if_range is None or if_range == etag):
            start = int(range_header.split("=")[1].split("-")[0])
            if start >= len(body):
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{len(body)}")
                handler.send_header("Content-Length", "0")
                handler.end_headers()
                return
            status = 206
        payload = body[start:]
        handler.send_response(status)
        handler.send_header("ETag", etag)
        handler.send_header("Content-Length", str(len(payload)))
        if status == 206:
            handler.send_header(
                "Content-Range",
                f"bytes {start}-{len(body) - 1}/{len(body)}",
            )
        handler.end_headers()
        if isinstance(fault, str) and fault.startswith("drop:"):
            handler.wfile.write(payload[:int(fault.split(":")[1])])
            handler.wfile.flush()
            handler.close_connection = True
            return
        handler.wfile.write(payload)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    """Persist partial data at 256-byte steps, so small drops can resume.

    A read cut off mid-chunk loses that chunk, so the resume offset is the
    last whole chunk on disk, not the number of bytes the server sent.
    """
    monkeypatch.setattr(ingest, "CHUNK_BYTES", 256)


@pytest.fixture
def server():
    instance = FaultServer()
    yield instance
    instance.close()


@pytest.fixture
def config(tmp_path):
    return RunConfig(
        raw_dir=tmp_path / "raw",
        max_retries=4,
        backoff_base=0.001,
        backoff_cap=0.01,
        timeout=(2.0, 2.0),
    )


@pytest.fixture(scope="module")
def parquet_bytes(tmp_path_factory) -> bytes:
    path = tmp_path_factory.mktemp("fixture") / "trips.parquet"
    with duckdb.connect(":memory:") as con:
        con.sql(
            "COPY (SELECT i, md5(i::VARCHAR) AS h FROM range(5000) t(i)) "
            f"TO '{path}' (FORMAT parquet)"
        )
    return path.read_bytes()


def parquet_artifact(url: str) -> Artifact:
    return Artifact("yellow", url, url.rsplit("/", 1)[-1], "parquet", 1)


def shapefile_zip(parts=(".shp", ".shx", ".dbf", ".prj")) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for suffix in parts:
            archive.writestr(f"taxi_zones/taxi_zones{suffix}", b"data")
    return buffer.getvalue()


def run(artifact, config):
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(config.raw_dir)
    result = ingest.ingest_artifact(
        artifact, config, manifest, threading.Event()
    )
    return result, manifest


def test_download_records_correct_checksum(server, config, parquet_bytes):
    url = server.add("/a.parquet", parquet_bytes)
    result, manifest = run(parquet_artifact(url), config)

    dest = config.raw_dir / "yellow" / "a.parquet"
    assert result.status == "downloaded"
    assert dest.read_bytes() == parquet_bytes
    entry = manifest.get("yellow/a.parquet")
    assert entry["sha256"] == hashlib.sha256(parquet_bytes).hexdigest()
    assert entry["rows"] == 5000
    assert entry["etag"] == '"v1"'
    sums = (config.raw_dir / "SHA256SUMS").read_text()
    assert sums == f"{entry['sha256']}  yellow/a.parquet\n"
    assert not list(dest.parent.glob("*.part*"))


def test_requests_identity_encoding_and_generic_agent(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    run(parquet_artifact(url), config)
    call = server.calls("/a.parquet")[0]
    assert call["accept_encoding"] == "identity"
    assert call["user_agent"] == ingest.USER_AGENT


def test_transient_errors_are_retried(server, config, parquet_bytes):
    url = server.add("/a.parquet", parquet_bytes)
    server.faults["/a.parquet"] = [503, 500, 429]
    result, _ = run(parquet_artifact(url), config)
    assert result.status == "downloaded"
    assert len(server.calls("/a.parquet")) == 4


def test_dropped_connection_resumes_with_range(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    server.faults["/a.parquet"] = ["drop:1000"]
    result, _ = run(parquet_artifact(url), config)

    calls = server.calls("/a.parquet")
    assert result.status == "downloaded"
    assert [call["range"] for call in calls] == [None, "bytes=768-"]
    assert calls[1]["if_range"] == '"v1"'
    dest = config.raw_dir / "yellow" / "a.parquet"
    assert dest.read_bytes() == parquet_bytes


def test_upstream_change_mid_download_never_splices(
    server, config, parquet_bytes, tmp_path
):
    old = parquet_bytes
    new_path = tmp_path / "new.parquet"
    with duckdb.connect(":memory:") as con:
        con.sql(
            f"COPY (SELECT i FROM range(7000) t(i)) TO '{new_path}' "
            "(FORMAT parquet)"
        )
    new = new_path.read_bytes()
    url = server.add("/a.parquet", old, '"v1"')
    artifact = parquet_artifact(url)

    # First run fails with partial bytes from v1, then upstream becomes v2.
    server.faults["/a.parquet"] = ["drop:1000"]
    one_shot = RunConfig(
        raw_dir=config.raw_dir, max_retries=0, timeout=config.timeout
    )
    with pytest.raises(ingest.PermanentError):
        run(artifact, one_shot)
    server.add("/a.parquet", new, '"v2"')

    result, manifest = run(artifact, config)
    dest = config.raw_dir / "yellow" / "a.parquet"
    last_call = server.calls("/a.parquet")[-1]
    assert last_call["range"] == "bytes=768-"
    assert last_call["if_range"] == '"v1"'
    assert result.status == "downloaded"
    assert dest.read_bytes() == new
    assert manifest.get("yellow/a.parquet")["etag"] == '"v2"'
    assert manifest.get("yellow/a.parquet")["rows"] == 7000


def test_complete_partial_resolves_through_416(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    dest = config.raw_dir / "yellow" / "a.parquet"
    dest.parent.mkdir(parents=True)
    part, meta_path = ingest._part_paths(dest)
    part.write_bytes(parquet_bytes)
    meta_path.write_text(json.dumps({"etag": '"v1"'}))

    result, _ = run(parquet_artifact(url), config)
    assert result.status == "downloaded"
    assert dest.read_bytes() == parquet_bytes
    assert len(server.calls("/a.parquet")) == 1


@pytest.mark.parametrize("status", [403, 404])
def test_permanent_status_is_not_retried(server, config, status):
    url = f"{server.base}/missing.parquet"
    server.faults["/missing.parquet"] = [status]
    with pytest.raises(ingest.PermanentError, match=str(status)):
        run(parquet_artifact(url), config)
    assert len(server.calls("/missing.parquet")) == 1
    assert not (config.raw_dir / "yellow" / "missing.parquet").exists()


def test_exhausted_retries_keep_partial_for_next_run(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    server.faults["/a.parquet"] = ["drop:1000"] + [503] * 4
    with pytest.raises(ingest.PermanentError, match="gave up after 5"):
        run(parquet_artifact(url), config)
    dest = config.raw_dir / "yellow" / "a.parquet"
    part, _ = ingest._part_paths(dest)
    assert not dest.exists()
    assert part.stat().st_size == 768

    result, _ = run(parquet_artifact(url), config)
    assert result.status == "downloaded"
    assert server.calls("/a.parquet")[-1]["range"] == "bytes=768-"


def test_html_error_page_never_reaches_final_path(server, config):
    url = server.add("/a.parquet", b"<html>Access Denied</html>" * 10)
    with pytest.raises(ingest.PermanentError, match="invalid payload"):
        run(parquet_artifact(url), config)
    dest = config.raw_dir / "yellow" / "a.parquet"
    part, meta_path = ingest._part_paths(dest)
    assert not dest.exists()
    assert not part.exists()
    assert not meta_path.exists()


def test_corrupt_parquet_with_valid_magic_is_rejected(server, config):
    body = b"PAR1" + b"\x00" * 200 + b"PAR1"
    url = server.add("/a.parquet", body)
    with pytest.raises(ingest.PermanentError, match="invalid payload"):
        run(parquet_artifact(url), config)


def test_second_run_makes_no_requests(server, config, parquet_bytes):
    url = server.add("/a.parquet", parquet_bytes)
    run(parquet_artifact(url), config)
    result, _ = run(parquet_artifact(url), config)
    assert result.status == "cached"
    assert len(server.calls("/a.parquet")) == 1


def test_existing_file_without_manifest_is_adopted(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    dest = config.raw_dir / "yellow" / "a.parquet"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(parquet_bytes)
    result, manifest = run(parquet_artifact(url), config)
    assert result.status == "adopted"
    assert manifest.get("yellow/a.parquet")["rows"] == 5000
    assert server.calls("/a.parquet") == []


def test_changed_size_is_an_error_not_a_silent_redownload(
    server, config, parquet_bytes
):
    url = server.add("/a.parquet", parquet_bytes)
    run(parquet_artifact(url), config)
    dest = config.raw_dir / "yellow" / "a.parquet"
    dest.write_bytes(parquet_bytes + b"x")
    with pytest.raises(ingest.PermanentError, match="--force"):
        run(parquet_artifact(url), config)
    assert len(server.calls("/a.parquet")) == 1


def test_verify_detects_same_size_tampering(server, config, parquet_bytes):
    url = server.add("/a.parquet", parquet_bytes)
    artifact = parquet_artifact(url)
    _, manifest = run(artifact, config)
    assert ingest.verify_artifact(artifact, config, manifest).status == (
        "verified"
    )

    dest = config.raw_dir / "yellow" / "a.parquet"
    tampered = bytearray(parquet_bytes)
    tampered[100] ^= 0xFF
    dest.write_bytes(tampered)
    result = ingest.verify_artifact(artifact, config, manifest)
    assert result.status == "failed"
    assert "mismatch" in result.detail


def test_zone_artifacts_are_validated(server, config):
    csv_body = b"LocationID,Borough,Zone,service_zone\n1,EWR,Newark,EWR\n"
    csv_url = server.add("/misc/taxi_zone_lookup.csv", csv_body)
    zip_url = server.add("/misc/taxi_zones.zip", shapefile_zip())

    csv_result, _ = run(ingest._zone_artifact(csv_url), config)
    zip_result, _ = run(ingest._zone_artifact(zip_url), config)
    assert csv_result.entry["rows"] == 1
    assert zip_result.status == "downloaded"
    assert (config.raw_dir / "zones" / "taxi_zones.zip").exists()


@pytest.mark.parametrize(
    "path, body",
    [
        ("/misc/bad.csv", b"wrong,columns\n1,2\n"),
        ("/misc/empty.csv", b"LocationID,Borough\n"),
        ("/misc/bad.zip", b"not a zip"),
        ("/misc/partial.zip", shapefile_zip(parts=(".shp", ".prj"))),
    ],
)
def test_invalid_zone_artifacts_are_rejected(server, config, path, body):
    url = server.add(path, body)
    with pytest.raises(ingest.PermanentError, match="invalid payload"):
        run(ingest._zone_artifact(url), config)


@pytest.mark.parametrize(
    "base",
    [
        "https://example.net",
        "https://example.net/",
        "https://example.net/trip-data",
        "https://example.net/trip-data/",
    ],
)
def test_trip_url_handles_either_config_form(monkeypatch, base):
    monkeypatch.setattr(ingest, "TLC_BASE_URL", base)
    artifact = ingest.build_artifacts(["hvfhv"], [3], False)[0]
    assert artifact.url == (
        "https://example.net/trip-data/fhvhv_tripdata_2025-03.parquet"
    )
    assert artifact.rel_path == "hvfhv/fhvhv_tripdata_2025-03.parquet"


def test_full_plan_is_36_trip_files_plus_two_zone_files():
    artifacts = ingest.build_artifacts()
    trips = [a for a in artifacts if a.kind == "parquet"]
    assert len(artifacts) == 38
    assert len(trips) == 36
    assert len({a.rel_path for a in artifacts}) == 38
    assert {a.service for a in trips} == {"yellow", "green", "hvfhv"}


def _manifest_with_rows(raw_dir, rows_by_rel):
    raw_dir.mkdir(parents=True)
    manifest = Manifest(raw_dir)
    for rel, rows in rows_by_rel.items():
        manifest.record(rel, {"sha256": "0" * 64, "rows": rows})
    return manifest


def test_baseline_match_and_mismatch(tmp_path):
    match = _manifest_with_rows(
        tmp_path / "ok",
        {
            "yellow/yellow_tripdata_2025-01.parquet": 3_475_226,
            "zones/taxi_zone_lookup.csv": 265,
        },
    )
    assert ingest.reconcile_with_baseline(match) == []

    mismatch = _manifest_with_rows(
        tmp_path / "bad",
        {"green/green_tripdata_2025-01.parquet": 1},
    )
    differences = ingest.reconcile_with_baseline(mismatch)
    assert len(differences) == 1
    assert "48,326" in differences[0]


def test_dry_run_touches_nothing(tmp_path, capsys):
    raw = tmp_path / "raw"
    code = ingest.main(
        ["--dry-run", "--months", "1", "--raw-dir", str(raw)]
    )
    assert code == 0
    assert not raw.exists()
    assert "5 artifacts" in capsys.readouterr().out


def test_cli_reports_failure_and_continues(monkeypatch, server, tmp_path):
    good = server.add("/misc/taxi_zone_lookup.csv", b"LocationID\n1\n")
    monkeypatch.setattr(ingest, "ZONE_LOOKUP_URL", good)
    monkeypatch.setattr(
        ingest, "ZONE_SHAPEFILE_URL", f"{server.base}/misc/taxi_zones.zip"
    )
    monkeypatch.setattr(ingest, "TLC_BASE_URL", server.base)
    raw = tmp_path / "raw"
    code = ingest.main(
        [
            "--services", "green", "--months", "1", "--raw-dir", str(raw),
            "--max-retries", "0", "--min-free-gb", "0",
        ]
    )
    assert code == 1
    assert (raw / "zones" / "taxi_zone_lookup.csv").exists()
    assert (raw / "_ingest.log").exists()


def test_cli_refuses_a_second_concurrent_run(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with (raw / ".ingest.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        code = ingest.main(["--no-zones", "--raw-dir", str(raw)])
    assert code == 2


def test_cli_refuses_to_start_without_disk_space(tmp_path):
    code = ingest.main(
        ["--no-zones", "--raw-dir", str(tmp_path), "--min-free-gb", "1e9"]
    )
    assert code == 2
