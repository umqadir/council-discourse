from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from pipeline import db
from pipeline.artifacts import read_json, read_jsonl
from pipeline.config import VOXTRAL_USD_PER_AUDIO_HOUR, voxtral_mode
from pipeline.models import Meeting
from pipeline.production import _voxtral_cost_usd, process_one
from pipeline.transcribe import _fixed_duration_audio_parts
from pipeline.voxtral_prod import (
    VOXTRAL_BATCH_ENDPOINT,
    VOXTRAL_BATCH_JOB_FILENAME,
    VoxtralBatchPending,
    _adopt_legacy_batch_state,
    _audio_packets_sha256,
    _batch_request_params_hash,
    _run_voxtral_batch_job,
    _transcribe_voxtral_parts_batch,
    transcribe_voxtral_production,
)


@pytest.fixture(autouse=True)
def _dummy_audio_fingerprint(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests here use a few bytes as the audio, which ffmpeg can't read."""
    if "real_audio" not in request.fixturenames:
        monkeypatch.setattr("pipeline.voxtral_prod._audio_packets_sha256",
                            lambda path: hashlib.sha256(path.read_bytes()).hexdigest())


def _part(path: Path, index: int = 1) -> dict[str, Any]:
    path.write_bytes(b"0" * 10_001)
    return {"index": index, "path": path, "offset_sec": float((index - 1) * 10), "speaker_suffix": "" if index == 1 else f"_part{index}"}


def _transcript(text: str, *, speaker: str = "speaker_0") -> dict[str, Any]:
    return {
        "text": text,
        "segments": [{"text": text, "start": 0.0, "end": 1.0, "speaker_id": speaker}],
        "usage": {"prompt_audio_seconds": 1.0},
    }


def test_batch_job_creation_payload_persists_before_poll_and_writes_parts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setenv("VOXTRAL_BATCH_POLL_INTERVAL_SEC", "0")
    monkeypatch.setattr("pipeline.voxtral_prod.time.sleep", lambda _delay: None)
    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    parts = [_part(meeting_dir / "part-1.m4a", 1), _part(meeting_dir / "part-2.m4a", 2)]
    posts: list[tuple[str, dict[str, Any]]] = []
    job_get_checked_state = False

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        posts.append((url, kwargs))
        if url.endswith("/files"):
            upload_index = len([item for item in posts if item[0].endswith("/files")])
            return httpx.Response(200, json={"id": f"file-{upload_index}"})
        assert url.endswith("/batch/jobs")
        return httpx.Response(200, json={"id": "job-1", "status": "RUNNING", "total_requests": 2})

    def fake_get(url: str, **_kwargs: Any) -> httpx.Response:
        nonlocal job_get_checked_state
        if url.endswith("/batch/jobs/job-1"):
            assert (meeting_dir / VOXTRAL_BATCH_JOB_FILENAME).exists()
            job_get_checked_state = True
            return httpx.Response(200, json={"id": "job-1", "status": "SUCCESS", "output_file": "out-1"})
        assert url.endswith("/files/out-1/content")
        content = "\n".join(
            [
                json.dumps({"custom_id": "1", "response": {"status_code": 200, "body": _transcript("One.")}}),
                json.dumps({"custom_id": "2", "response": {"status_code": 200, "body": _transcript("Two.")}}),
            ]
        )
        return httpx.Response(200, content=(content + "\n").encode())

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)

    _run_voxtral_batch_job(
        meeting_dir,
        parts,
        "voxtral-mini-2602",
        ["Julie Menin", "DOT"],
        meeting_key="m1",
    )

    assert job_get_checked_state is True
    create_payload = posts[-1][1]["json"]
    assert create_payload["endpoint"] == VOXTRAL_BATCH_ENDPOINT
    assert create_payload["model"] == "voxtral-mini-2602"
    assert create_payload["input_files"] == ["file-3"]
    batch_upload = posts[2][1]["files"]["file"]
    rows = [json.loads(line) for line in batch_upload[1].decode().splitlines()]
    assert [row["custom_id"] for row in rows] == ["1", "2"]
    assert rows[0]["body"] == {
        "context_bias": ["Julie-Menin", "DOT"],
        "diarize": True,
        "file_id": "file-1",
        "timestamp_granularities": ["segment"],
    }
    state = read_json(meeting_dir / VOXTRAL_BATCH_JOB_FILENAME)
    assert state["job_id"] == "job-1"
    assert state["input_file_ids"] == ["file-3"]
    assert sorted(state["chunk_custom_id_map"]) == ["1", "2"]
    assert read_json(meeting_dir / "voxtral-transcript-part-1.json")["text"] == "One."
    assert read_json(meeting_dir / "voxtral-transcript-part-2.json")["segments"][0]["speaker_id"] == "speaker_0"


def test_batch_reattaches_existing_job_without_resubmitting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    parts = [_part(meeting_dir / "part-1.m4a", 1)]
    params_hash = _batch_request_params_hash(parts, "voxtral-mini-2602")
    (meeting_dir / VOXTRAL_BATCH_JOB_FILENAME).write_text(
        json.dumps({"job_id": "job-existing", "request_params_hash": params_hash}) + "\n"
    )

    def fake_post(*_args: Any, **_kwargs: Any) -> httpx.Response:
        raise AssertionError("reattach must not create a new job")

    def fake_get(url: str, **_kwargs: Any) -> httpx.Response:
        if url.endswith("/batch/jobs/job-existing"):
            return httpx.Response(200, json={"id": "job-existing", "status": "SUCCESS", "output_file": "out-1"})
        assert url.endswith("/files/out-1/content")
        return httpx.Response(
            200,
            content=(json.dumps({"custom_id": "1", "response": {"status_code": 200, "body": _transcript("Done.")}}) + "\n").encode(),
        )

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)

    _run_voxtral_batch_job(meeting_dir, parts, "voxtral-mini-2602", [], meeting_key="m1")

    assert read_json(meeting_dir / "voxtral-transcript-part-1.json")["text"] == "Done."


def test_batch_params_hash_mismatch_resubmits_and_overwrites_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    parts = [_part(meeting_dir / "part-1.m4a", 1)]
    (meeting_dir / VOXTRAL_BATCH_JOB_FILENAME).write_text(
        json.dumps({"job_id": "old-job", "request_params_hash": "stale"}) + "\n"
    )
    post_count = 0

    def fake_post(url: str, **_kwargs: Any) -> httpx.Response:
        nonlocal post_count
        post_count += 1
        if url.endswith("/files"):
            return httpx.Response(200, json={"id": f"new-file-{post_count}"})
        return httpx.Response(200, json={"id": "new-job", "status": "SUCCESS", "output_file": "out-1"})

    def fake_get(url: str, **_kwargs: Any) -> httpx.Response:
        assert url.endswith("/files/out-1/content")
        return httpx.Response(
            200,
            content=(json.dumps({"custom_id": "1", "response": {"status_code": 200, "body": _transcript("New.")}}) + "\n").encode(),
        )

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)

    _run_voxtral_batch_job(meeting_dir, parts, "voxtral-mini-2602", [], meeting_key="m1")

    assert post_count == 3
    assert read_json(meeting_dir / VOXTRAL_BATCH_JOB_FILENAME)["job_id"] == "new-job"


def test_completed_batch_merges_part_files_like_sync_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    parts = [_part(meeting_dir / "part-1.m4a", 1), _part(meeting_dir / "part-2.m4a", 2)]

    def fake_post(url: str, **_kwargs: Any) -> httpx.Response:
        if url.endswith("/files"):
            return httpx.Response(200, json={"id": f"file-{fake_post.calls}"})
        return httpx.Response(200, json={"id": "job-1", "status": "SUCCESS", "output_file": "out-1"})

    fake_post.calls = 0  # type: ignore[attr-defined]

    def counted_post(url: str, **kwargs: Any) -> httpx.Response:
        fake_post.calls += 1  # type: ignore[attr-defined]
        return fake_post(url, **kwargs)

    def fake_get(url: str, **_kwargs: Any) -> httpx.Response:
        assert url.endswith("/files/out-1/content")
        content = "\n".join(
            [
                json.dumps({"custom_id": "1", "response": {"status_code": 200, "body": _transcript("One.", speaker="speaker_a")}}),
                json.dumps({"custom_id": "2", "response": {"status_code": 200, "body": _transcript("Two.", speaker="speaker_b")}}),
            ]
        )
        return httpx.Response(200, content=(content + "\n").encode())

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", counted_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)

    utterances, labeled, merged, _records = _transcribe_voxtral_parts_batch(
        meeting_dir,
        parts,
        "voxtral-mini-2602",
        [],
        meeting_key="m1",
    )

    assert utterances == [{"t0": 0.0, "t1": 1.0, "text": "One."}, {"t0": 10.0, "t1": 11.0, "text": "Two."}]
    assert [row["label"] for row in labeled] == ["speaker_a", "speaker_b_part2"]
    assert merged["text"] == "One.\nTwo."
    assert read_json(meeting_dir / "voxtral-transcript-part-2.json") == _transcript("Two.", speaker="speaker_b")


def test_voxtral_mode_defaults_to_validated_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Revalidated 2026-09-21 on paired hearing and roll-call clips: batch now
    # preserves diarization, unlike the July endpoint. Runtime gate below
    # prevents the old silent failure from reaching publication.
    monkeypatch.delenv("COUNCIL_VOXTRAL_MODE", raising=False)
    assert voxtral_mode() == "batch"
    assert VOXTRAL_USD_PER_AUDIO_HOUR == 0.09
    monkeypatch.setenv("COUNCIL_VOXTRAL_MODE", "batch")
    assert voxtral_mode() == "batch"
    monkeypatch.setattr("pipeline.transcribe.current_roster", lambda _date: [])
    meeting_dir = tmp_path / "meeting"
    meeting_dir.mkdir()
    (meeting_dir / "audio.m4a").write_bytes(b"0" * 10_001)
    meeting = Meeting(meeting_key="m1", meeting_dir=meeting_dir, duration_seconds=1.0)
    calls: list[str] = []

    def fake_batch(_meeting_dir, _parts, _model, _context_bias, *, meeting_key):
        calls.append(f"batch:{meeting_key}")
        return (
            [{"t0": 0.0, "t1": 1.0, "text": "Hello."}],
            [{"t0": 0.0, "t1": 1.0, "text": "Hello.", "label": "speaker_0"}],
            {"text": "Hello.", "segments": [{"text": "Hello.", "start": 0.0, "end": 1.0, "speaker_id": "speaker_0"}], "usage": {}},
            [],
        )

    monkeypatch.setattr("pipeline.voxtral_prod._transcribe_voxtral_parts_batch", fake_batch)

    transcribe_voxtral_production(meeting)

    assert calls == ["batch:m1"]
    assert read_json(meeting_dir / "transcribe-meta.json")["mode"] == "batch"

    for name in ("utterances.jsonl", "utterances-labeled.jsonl", "transcribe-meta.json", "voxtral-transcript.json"):
        (meeting_dir / name).unlink()
    monkeypatch.setenv("COUNCIL_VOXTRAL_MODE", "sync")

    def fake_sync(_audio: Path, _model: str, _bias: list[str]):
        return _transcript("Sync."), {"wall_clock_sec": 0.01, "http_status": 200, "attempts": 1}

    transcribe_voxtral_production(meeting, request_func=fake_sync)

    assert read_json(meeting_dir / "transcribe-meta.json")["mode"] == "sync"
    assert read_jsonl(meeting_dir / "utterances.jsonl")[0]["text"] == "Sync."


def test_voxtral_sync_cost_uses_sync_rate(tmp_path: Path) -> None:
    meta = tmp_path / "transcribe-meta.json"
    meta.write_text(json.dumps({"audio_duration_sec": 7200, "mode": "sync"}) + "\n")

    assert _voxtral_cost_usd(meta) == 0.36


def test_process_one_batch_pending_is_not_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    db.update_meeting(conn, "m1", {"process_attempts": 2})
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("pipeline.production._stage_fetch", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("pipeline.production._stage_prepare", lambda *_args, **_kwargs: None)

    def pending_transcribe(*_args: Any, **_kwargs: Any) -> None:
        raise VoxtralBatchPending("job-1", "RUNNING", 1.0)

    monkeypatch.setattr("pipeline.production._stage_transcribe_voxtral", pending_transcribe)
    result_json = tmp_path / "result.json"

    assert process_one(db_path, "m1", result_json=result_json, fail_on_error=True) == 0

    row = db.get_meeting(db.connect(db_path), "m1")
    result = json.loads(result_json.read_text())
    assert result["status"] == "pending"
    assert "job-1" in result["note"]
    assert row["process_attempts"] == 2
    assert row["last_error"] is None


def test_undiarized_batch_output_is_rejected_before_checkpoint(tmp_path, monkeypatch):
    from pipeline import voxtral_prod as v
    parts = [_part(tmp_path / 'audio.m4a')]
    monkeypatch.setattr(v, '_batch_output_rows', lambda *a: [
        {'custom_id':'1','response':{'status_code':200,'body':_transcript('Speech.', speaker=None)}}])
    assert v._write_completed_batch_parts(tmp_path, parts, {}, 'test-key') == {'1': '100% of its speech has no speaker label'}
    assert not (tmp_path / 'voxtral-transcript-part-1.json').exists()


def _source_parts(meeting_dir: Path, audio_bytes: bytes, part_bytes: bytes) -> list[dict[str, Any]]:
    source = meeting_dir / "audio.m4a"
    source.write_bytes(audio_bytes)
    parts = []
    for index in (1, 2):
        path = meeting_dir / f"voxtral-part-{index}.m4a"
        path.write_bytes(part_bytes)
        part = {"index": index, "path": path, "source_audio_file": str(source), "offset_sec": float((index - 1) * 1800),
                "speaker_suffix": "" if index == 1 else f"_part{index}", "split_end_sec": float(index * 1800)}
        if index > 1:
            part["split_start_sec"] = float((index - 1) * 1800)
        parts.append(part)
    return parts


def test_batch_fingerprint_ignores_speech_hints_and_reencoded_part_sizes(tmp_path: Path) -> None:
    first = _batch_request_params_hash(_source_parts(tmp_path, b"A" * 50_000, b"x" * 100), "voxtral-mini-2602")
    reencoded = _batch_request_params_hash(_source_parts(tmp_path, b"A" * 50_000, b"y" * 137), "voxtral-mini-2602")
    assert first == reencoded
    other_audio = _batch_request_params_hash(_source_parts(tmp_path, b"B" * 50_000, b"x" * 100), "voxtral-mini-2602")
    assert other_audio != first


def test_batch_reattaches_after_speech_hint_change_without_resubmitting(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    parts = _source_parts(tmp_path, b"A" * 50_000, b"x" * 100)
    (tmp_path / VOXTRAL_BATCH_JOB_FILENAME).write_text(json.dumps({
        "job_id": "job-1", "fingerprint_version": 3,
        "request_params_hash": _batch_request_params_hash(parts, "voxtral-mini-2602")}) + "\n")
    (tmp_path / "voxtral-part-2.m4a").write_bytes(b"z" * 333)  # re-encoded on a new runner

    def fake_post(*_a: Any, **_k: Any) -> httpx.Response:
        raise AssertionError("must reattach, not submit a second paid job")

    def fake_get(url: str, **_k: Any) -> httpx.Response:
        if url.endswith("/batch/jobs/job-1"):
            return httpx.Response(200, json={"id": "job-1", "status": "SUCCESS", "output_file": "out-1"})
        content = "\n".join(json.dumps({"custom_id": c, "response": {"status_code": 200, "body": _transcript(c)}}) for c in ("1", "2"))
        return httpx.Response(200, content=(content + "\n").encode())

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)
    _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", ["New Hint", "Julie Menin"], meeting_key="m1")
    assert read_json(tmp_path / "voxtral-transcript-part-2.json")["text"] == "2"


def test_batch_adopts_legacy_fingerprint_state_covering_same_parts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    parts = _source_parts(tmp_path, b"A" * 50_000, b"x" * 100)
    (tmp_path / VOXTRAL_BATCH_JOB_FILENAME).write_text(json.dumps({
        "job_id": "job-legacy", "request_params_hash": "old-style-hash",
        "chunk_custom_id_map": {"1": {}, "2": {}}}) + "\n")

    def fake_post(*_a: Any, **_k: Any) -> httpx.Response:
        raise AssertionError("legacy in-flight job must be reattached")

    def fake_get(url: str, **_k: Any) -> httpx.Response:
        if url.endswith("/batch/jobs/job-legacy"):
            return httpx.Response(200, json={"id": "job-legacy", "status": "RUNNING"})
        raise AssertionError(url)

    monkeypatch.setenv("VOXTRAL_BATCH_POLL_BUDGET_SEC", "0")
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)
    with pytest.raises(VoxtralBatchPending):
        _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", [], meeting_key="m1")


@pytest.fixture
def real_audio(tmp_path: Path) -> Path:
    """Three seconds of tone, as the recording an audio track is taken from."""
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    source = tmp_path / "recording.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:a", "aac", str(source)], check=True)
    return source


def _extract_like_another_ffmpeg(source: Path, audio: Path, version: str) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source), "-vn", "-c:a", "copy", "-fflags", "+bitexact",
                    "-metadata", f"comment={version}", str(audio)], check=True)


def test_ffmpeg_change_mid_job_keeps_the_submitted_job(tmp_path: Path, monkeypatch, real_audio: Path) -> None:
    """A new runner image re-extracts the same audio with other container bytes
    and a slightly different measured length."""
    monkeypatch.setenv("VOXTRAL_BATCH_POLL_BUDGET_SEC", "0")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    submitted: list[str] = []

    def fake_post(url: str, **_k: Any) -> httpx.Response:
        if url.endswith("/files"):
            return httpx.Response(200, json={"id": "file-1"})
        submitted.append(f"job-{len(submitted) + 1}")
        return httpx.Response(200, json={"id": submitted[-1], "status": "RUNNING"})

    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get",
                        lambda url, **_k: httpx.Response(200, json={"id": url.rsplit("/", 1)[-1], "status": "RUNNING"}))
    audio = tmp_path / "audio.m4a"
    file_hashes = set()
    for version, duration in (("8.0", 3.0), ("9.1", 3.02)):
        _extract_like_another_ffmpeg(real_audio, audio, version)
        file_hashes.add(hashlib.sha256(audio.read_bytes()).hexdigest())
        parts, _reason = _fixed_duration_audio_parts(audio, duration, 2.0, tmp_path, prefix="voxtral")
        with pytest.raises(VoxtralBatchPending):
            _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", [], meeting_key="m1")
    assert len(file_hashes) == 2
    assert submitted == ["job-1"]


def test_audio_fingerprint_tells_recordings_apart_and_never_guesses(tmp_path: Path, real_audio: Path) -> None:
    other = tmp_path / "other.m4a"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=880:duration=3",
                    "-c:a", "aac", str(other)], check=True)
    assert _audio_packets_sha256(real_audio) != _audio_packets_sha256(other)
    (tmp_path / "broken.m4a").write_bytes(b"0" * 100)
    with pytest.raises(RuntimeError, match="could not fingerprint"):
        _audio_packets_sha256(tmp_path / "broken.m4a")


@pytest.mark.parametrize("offsets, adopted", [((0.0, 1800.0), True), ((0.0, 900.0), False)])
def test_batch_adopts_file_byte_fingerprint_only_for_the_same_parts(tmp_path: Path, offsets, adopted) -> None:
    parts = _source_parts(tmp_path, b"A" * 50_000, b"x" * 100)
    state = {"job_id": "job-1", "fingerprint_version": 2, "request_params_hash": "file-bytes-hash",
             "chunk_custom_id_map": {str(i + 1): {"offset_sec": offset} for i, offset in enumerate(offsets)}}
    assert _adopt_legacy_batch_state(state, "new-hash", parts) is adopted


def _failing_batch_api(monkeypatch, statuses: dict[str, str]) -> list[str]:
    created: list[str] = []

    def fake_post(url: str, **_k: Any) -> httpx.Response:
        if url.endswith("/files"):
            return httpx.Response(200, json={"id": f"file-{len(created)}"})
        job_id = f"job-{len(created) + 1}"
        created.append(job_id)
        return httpx.Response(200, json={"id": job_id, "status": "QUEUED"})

    def fake_get(url: str, **_k: Any) -> httpx.Response:
        for job_id, status in statuses.items():
            if url.endswith(f"/batch/jobs/{job_id}"):
                return httpx.Response(200, json={"id": job_id, "status": status, "output_file": "out-1", "errors": ["boom"]})
        assert url.endswith("/files/out-1/content")
        return httpx.Response(200, content=(json.dumps({"custom_id": "1", "response": {"status_code": 200, "body": _transcript("Ok.")}}) + "\n").encode())

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr("pipeline.voxtral_prod.time.sleep", lambda _delay: None)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)
    return created


def test_failed_batch_job_is_resubmitted_once(tmp_path: Path, monkeypatch) -> None:
    created = _failing_batch_api(monkeypatch, {"job-1": "FAILED", "job-2": "SUCCESS"})
    parts = [_part(tmp_path / "part-1.m4a", 1)]
    _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", [], meeting_key="m1")
    assert created == ["job-1", "job-2"]
    state = read_json(tmp_path / VOXTRAL_BATCH_JOB_FILENAME)
    assert state["job_id"] == "job-2"
    assert [item["job_id"] for item in state["failed_jobs"]] == ["job-1"]
    assert read_json(tmp_path / "voxtral-transcript-part-1.json")["text"] == "Ok."


def test_failed_batch_resubmission_is_bounded_across_runs(tmp_path: Path, monkeypatch) -> None:
    created = _failing_batch_api(monkeypatch, {"job-1": "FAILED", "job-2": "FAILED"})
    parts = [_part(tmp_path / "part-1.m4a", 1)]
    with pytest.raises(RuntimeError, match="already resubmitted 1x"):
        _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", [], meeting_key="m1")
    assert created == ["job-1", "job-2"]
    # The next run reattaches the failed job and stops without paying again.
    with pytest.raises(RuntimeError, match="already resubmitted 1x"):
        _run_voxtral_batch_job(tmp_path, parts, "voxtral-mini-2602", [], meeting_key="m1")
    assert created == ["job-1", "job-2"]
    state = read_json(tmp_path / VOXTRAL_BATCH_JOB_FILENAME)
    assert [item["job_id"] for item in state["failed_jobs"]] == ["job-1", "job-2"]


def _batch_api_with_outputs(monkeypatch, outputs: dict[str, dict[str, dict[str, Any] | None]]) -> list[list[str]]:
    """Each job succeeds with the given transcript per part (None: that part failed). Returns the parts sent per job."""
    submitted: list[list[str]] = []

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        if url.endswith("/files"):
            name, content = kwargs["files"]["file"][:2]
            if name.endswith(".jsonl"):
                submitted.append([json.loads(line)["custom_id"] for line in content.decode().splitlines()])
            return httpx.Response(200, json={"id": "file"})
        return httpx.Response(200, json={"id": f"job-{len(submitted)}", "status": "QUEUED"})

    def fake_get(url: str, **_k: Any) -> httpx.Response:
        if "/batch/jobs/" in url:
            job_id = url.rsplit("/", 1)[1]
            return httpx.Response(200, json={"id": job_id, "status": "SUCCESS", "output_file": f"out-{job_id}"})
        job_id = url.split("/files/out-")[1].split("/")[0]
        rows = [
            {"custom_id": part, "response": {"status_code": 200, "body": body}} if body else {"custom_id": part, "error": {"message": "boom"}}
            for part, body in outputs[job_id].items()
        ]
        return httpx.Response(200, content="\n".join(json.dumps(row) for row in rows).encode())

    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
    monkeypatch.setattr("pipeline.voxtral_prod.time.sleep", lambda _delay: None)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.post", fake_post)
    monkeypatch.setattr("pipeline.voxtral_prod.httpx.get", fake_get)
    return submitted


def _transcribe_parts(meeting_dir: Path, parts: list[dict[str, Any]]) -> list[str]:
    utterances, *_rest = _transcribe_voxtral_parts_batch(meeting_dir, parts, "voxtral-mini-2602", [], meeting_key="m1")
    return [row["text"] for row in utterances]


def test_unusable_part_keeps_the_good_ones_and_is_the_only_one_resubmitted(tmp_path: Path, monkeypatch) -> None:
    submitted = _batch_api_with_outputs(monkeypatch, {
        "job-1": {"1": _transcript("One.", speaker=None), "2": _transcript("Two."), "3": _transcript("Three.")},
        "job-2": {"1": _transcript("One.")},
    })
    parts = [_part(tmp_path / f"part-{index}.m4a", index) for index in (1, 2, 3)]
    assert _transcribe_parts(tmp_path, parts) == ["One.", "Two.", "Three."]
    assert submitted == [["1", "2", "3"], ["1"]]


def test_succeeded_job_with_only_failed_parts_is_resubmitted_once(tmp_path: Path, monkeypatch) -> None:
    submitted = _batch_api_with_outputs(monkeypatch, {"job-1": {"1": None}, "job-2": {"1": _transcript("Ok.")}})
    assert _transcribe_parts(tmp_path, [_part(tmp_path / "part-1.m4a")]) == ["Ok."]
    assert submitted == [["1"], ["1"]]


def test_resubmission_after_success_without_transcripts_is_bounded_across_runs(tmp_path: Path, monkeypatch) -> None:
    submitted = _batch_api_with_outputs(monkeypatch, {
        "job-1": {"1": _transcript("One."), "2": None}, "job-2": {"2": None}})
    parts = [_part(tmp_path / f"part-{index}.m4a", index) for index in (1, 2)]
    for _run in range(3):
        with pytest.raises(RuntimeError, match="already resubmitted 1x"):
            _transcribe_parts(tmp_path, parts)
    assert submitted == [["1", "2"], ["2"]]
    assert read_json(tmp_path / "voxtral-transcript-part-1.json")["text"] == "One."


def test_part_completeness_check(tmp_path: Path) -> None:
    from pipeline.voxtral_prod import _voxtral_part_problem

    part = {"index": 2, "offset_sec": 1800.0, "split_end_sec": 3600.0}
    silent = {"text": "", "segments": []}
    labelled = [{"text": "word " * 9, "start": 0.0, "end": 1.0, "speaker_id": "s0"}]
    unlabelled = [{"text": "word " * 9, "start": 1.0, "end": 2.0, "speaker_id": None}]
    assert _voxtral_part_problem({}, part, tmp_path) == "no segment list"
    assert _voxtral_part_problem({"text": "Hello.", "segments": []}, part, tmp_path) == "text without timed segments"
    assert "no speaker label" in _voxtral_part_problem({"segments": labelled + unlabelled * 99}, part, tmp_path)
    assert _voxtral_part_problem({"segments": labelled * 99 + unlabelled}, part, tmp_path) is None
    assert _voxtral_part_problem(silent, part, tmp_path) is None  # a recess, as far as anything shows

    captions = tmp_path / "captions-clean.jsonl"
    captions.write_text(json.dumps({"t": 100.0, "text": "word " * 200}) + "\n")
    assert _voxtral_part_problem(silent, part, tmp_path) is None  # the captioned speech is in another part
    captions.write_text(json.dumps({"t": 2000.0, "text": "word " * 200}) + "\n")
    assert _voxtral_part_problem(silent, part, tmp_path) == "0 words where the captions have 200"
    assert _voxtral_part_problem({"segments": labelled * 20}, part, tmp_path) is None
