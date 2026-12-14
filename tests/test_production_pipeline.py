from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline import db
from pipeline.artifacts import read_jsonl
from pipeline.cli import main as cli_main
from pipeline.models import Meeting
from pipeline.production import (
    _reconcile_artifacts,
    merge_results,
    pending_matrix_json,
    process_one,
    select_process_candidates,
)
from pipeline.stages import transcribe
from pipeline.voxtral_prod import _transcribe_voxtral_parts_resumable


def test_pending_matrix_json_includes_only_incomplete_meetings(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "registry.db")
    db.upsert_meeting(
        conn,
        {"meeting_key": "pending", "viebit_filename": "pending", "event_date": "2026-06-25T10:00:00"},
    )
    db.upsert_meeting(
        conn,
        {"meeting_key": "done", "viebit_filename": "done", "event_date": "2026-06-25T14:00:00"},
    )
    db.update_meeting(
        conn,
        "done",
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
            "chapterize_status": "chapterized",
        },
    )

    matrix = json.loads(pending_matrix_json(conn))

    assert [item["meeting_key"] for item in matrix["include"]] == ["pending"]


def test_pending_matrix_requires_legistar_match_and_post_floor_date(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "registry.db")
    # Pre-floor despite a Legistar match: excluded.
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "old-event-date",
            "viebit_filename": "old-event-date",
            "event_date": "2026-06-10T10:00:00",
        },
    )
    # Recent recording but no Legistar match yet: excluded until enriched.
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "recent-unmatched",
            "viebit_filename": "recent-unmatched",
            "viebit_pub_date": "2026-06-25T12:00:00+00:00",
        },
    )
    # Recent and matched: included.
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "recent-matched",
            "viebit_filename": "recent-matched",
            "event_date": "2026-06-25T10:00:00",
        },
    )

    matrix = json.loads(pending_matrix_json(conn))

    assert [item["meeting_key"] for item in matrix["include"]] == ["recent-matched"]


def test_status_includes_truncated_last_error(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(
        conn,
        {"meeting_key": "m1", "viebit_filename": "m1", "event_date": "2026-06-25T10:00:00"},
    )
    long_error = "verification failed because " + ("x" * 80)
    db.update_meeting(conn, "m1", {"last_error": long_error})

    assert cli_main(["status", "--db", str(db_path), "--limit", "1"]) == 0

    out = capsys.readouterr().out
    assert "error" in out.splitlines()[0]
    assert "verification failed because" in out
    assert ("x" * 80) not in out


def test_ci_health_prints_errors_unmatched_count_and_newest_date(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    # Stale AND inside coverage counts; pre-floor rows are deliberately ignored.
    db.upsert_meeting(
        conn,
        {"meeting_key": "stale-unmatched", "viebit_filename": "stale-unmatched", "viebit_pub_date": "2026-06-22T00:00:00+00:00"},
    )
    db.upsert_meeting(
        conn,
        {"meeting_key": "pre-floor-unmatched", "viebit_filename": "pre-floor-unmatched", "viebit_pub_date": "2000-01-01T00:00:00+00:00"},
    )
    db.upsert_meeting(
        conn,
        {"meeting_key": "err", "viebit_filename": "err", "event_date": "2026-06-25T10:00:00"},
    )
    db.update_meeting(conn, "err", {"last_error": "bad things happened " + ("y" * 220)})

    assert cli_main(["ci-health", "--db", str(db_path)]) == 0

    out = capsys.readouterr().out
    assert "err: bad things happened" in out
    assert "stale_unmatched_viebit_rows_older_than_7d=1" in out
    assert "newest_event_date=2026-06-25T10:00:00" in out

    db.upsert_meeting(conn, {"meeting_key": "future", "viebit_filename": "future", "event_date": "2099-01-01"})
    db.upsert_meeting(conn, {"meeting_key": "done", "viebit_filename": "done", "event_date": "2026-06-24"})
    db.update_meeting(conn, "done", {"chapterize_status": "chapterized"})
    assert cli_main(["ci-health", "--db", str(db_path)]) == 0
    out = capsys.readouterr().out
    assert "newest_event_date=2099-01-01" in out
    assert "newest_completed_event_date=2026-06-24" in out


def test_process_one_dry_run_writes_mergeable_result_without_mutating_status(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    result_json = tmp_path / "result.json"

    assert process_one(db_path, "m1", result_json=result_json, dry_run=True) == 0

    result = json.loads(result_json.read_text())
    row = db.get_meeting(db.connect(db_path), "m1")
    assert result["status"] == "complete"
    assert [stage["status"] for stage in result["stages"]] == ["would_run"] * 5
    assert row["fetch_status"] == "pending"
    assert row["chapterize_status"] == "stubbed"


def test_registry_dedupe_merges_paid_statuses_before_deleting_event_row(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "registry.db")
    event = db.upsert_meeting(
        conn,
        {
            "legistar_event_id": 123,
            "event_date": "2026-06-25T10:00:00",
            "body_name": "Committee on Finance",
        },
    )
    db.update_meeting(
        conn,
        str(event["meeting_key"]),
        {
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
        },
    )
    db.upsert_meeting(conn, {"viebit_filename": "NYCC-PV_260625-100000", "viebit_hash": "abc"})

    merged = db.upsert_meeting(
        conn,
        {
            "legistar_event_id": 123,
            "viebit_filename": "NYCC-PV_260625-100000",
        },
    )

    assert merged["meeting_key"] == "NYCC-PV_260625-100000"
    assert merged["event_date"] == "2026-06-25T10:00:00"
    assert merged["viebit_hash"] == "abc"
    assert merged["transcribe_status"] == "transcribed"
    assert merged["name_speakers_status"] == "named"
    with pytest.raises(KeyError):
        db.get_meeting(conn, "event-123")


def test_registry_dedupe_prefers_completed_event_row_over_pristine_filename_row(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "registry.db")
    event = db.upsert_meeting(
        conn,
        {
            "legistar_event_id": 456,
            "event_date": "2026-06-25T10:00:00",
            "body_name": "Committee on Finance",
        },
    )
    db.update_meeting(
        conn,
        str(event["meeting_key"]),
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
            "chapterize_status": "chapterized",
        },
    )
    db.upsert_meeting(conn, {"viebit_filename": "NYCC-PV_260625-110000", "viebit_hash": "def"})

    merged = db.upsert_meeting(
        conn,
        {
            "legistar_event_id": 456,
            "viebit_filename": "NYCC-PV_260625-110000",
        },
    )

    assert merged["meeting_key"] == "event-456"
    assert merged["viebit_filename"] == "NYCC-PV_260625-110000"
    assert merged["viebit_hash"] == "def"
    assert merged["chapterize_status"] == "chapterized"
    with pytest.raises(KeyError):
        db.get_meeting(conn, "nycc-pv_260625-110000")


def test_merge_results_updates_single_writer_registry(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    row = dict(db.get_meeting(conn, "m1"))
    row.update(
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
            "chapterize_status": "chapterized",
        }
    )
    (results_dir / "m1.json").write_text(json.dumps({"meeting_key": "m1", "row": row}) + "\n")

    assert merge_results(db_path, results_dir) == 1

    merged = db.get_meeting(db.connect(db_path), "m1")
    assert merged["chapterize_status"] == "chapterized"


def test_merge_results_does_not_regress_completed_statuses(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    db.update_meeting(
        conn,
        "m1",
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
            "chapterize_status": "chapterized",
            "process_attempts": 3,
            "cost_usd": 1.23,
        },
    )
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    row = dict(db.get_meeting(conn, "m1"))
    row.update(
        {
            "fetch_status": "pending",
            "prepare_status": "pending",
            "transcribe_status": "pending",
            "diarize_status": "pending",
            "name_speakers_status": "pending",
            "chapterize_status": "pending",
            "process_attempts": 2,
            "cost_usd": None,
        }
    )
    (results_dir / "m1.json").write_text(json.dumps({"meeting_key": "m1", "row": row}) + "\n")

    assert merge_results(db_path, results_dir) == 1

    merged = db.get_meeting(db.connect(db_path), "m1")
    assert merged["fetch_status"] == "fetched"
    assert merged["chapterize_status"] == "chapterized"
    assert merged["process_attempts"] == 3
    assert merged["cost_usd"] == 1.23

    row["process_attempts"] = 0
    row["cost_usd"] = 2.5
    (results_dir / "m1.json").write_text(json.dumps({"meeting_key": "m1", "row": row}) + "\n")

    assert merge_results(db_path, results_dir) == 1
    merged = db.get_meeting(db.connect(db_path), "m1")
    assert merged["process_attempts"] == 0
    assert merged["cost_usd"] == 2.5


def test_merge_results_never_reverts_newer_legistar_metadata(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "m1",
            "viebit_filename": "m1",
            "body_name": "Committee on Health",
            "event_date": "2026-10-21T10:00:00",
            "agenda_pdf_url": "https://legistar.example/old.pdf",
        },
    )
    stale_row = dict(db.get_meeting(conn, "m1"))
    stale_row.update(
        {
            "fetch_status": "fetched",
            "chapterize_status": "chapterized",
            "process_attempts": 0,
            "cost_usd": 0.42,
            "last_error": None,
            "duration_seconds": 5340.0,
        }
    )
    # Discover refreshes Legistar metadata after the processing run finished.
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "m1",
            "viebit_filename": "m1",
            "body_name": "Committee on Mental Health",
            "event_date": "2026-10-21T13:00:00",
            "agenda_pdf_url": "https://legistar.example/final.pdf",
            "minutes_pdf_url": "https://legistar.example/minutes.pdf",
        },
    )
    db.update_meeting(conn, "m1", {"last_error": "old failure"})
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "m1.json").write_text(json.dumps({"meeting_key": "m1", "row": stale_row}) + "\n")

    assert merge_results(db_path, results_dir) == 1
    assert merge_results(db_path, results_dir) == 1  # re-merged every run

    merged = db.get_meeting(db.connect(db_path), "m1")
    assert merged["body_name"] == "Committee on Mental Health"
    assert merged["event_date"] == "2026-10-21T13:00:00"
    assert merged["agenda_pdf_url"] == "https://legistar.example/final.pdf"
    assert merged["minutes_pdf_url"] == "https://legistar.example/minutes.pdf"
    assert merged["fetch_status"] == "fetched"
    assert merged["chapterize_status"] == "chapterized"
    assert merged["cost_usd"] == 0.42
    assert merged["last_error"] is None
    assert merged["duration_seconds"] == 5340.0


def test_merge_results_finds_nested_result_json_and_skips_artifacts(tmp_path: Path) -> None:
    # Mirrors the real CI layout: upload-artifact@v4 roots each artifact at the
    # least-common-ancestor of its paths, so the result JSON downloads to
    # results/processed-results/<key>.json (nested one level), while meeting
    # artifacts (no "row" key) land under results/meetings/<key>/. The nested
    # result MUST merge; the artifacts must be ignored — by content, not depth.
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    results_dir = tmp_path / "results"
    (results_dir / "processed-results").mkdir(parents=True)
    (results_dir / "meetings" / "m1").mkdir(parents=True)

    row = dict(db.get_meeting(conn, "m1"))
    row["fetch_status"] = "fetched"
    row["chapterize_status"] = "chapterized"
    (results_dir / "processed-results" / "m1.json").write_text(
        json.dumps({"meeting_key": "m1", "status": "complete", "row": row}) + "\n"
    )
    # Realistic meeting artifacts have no top-level "row" key.
    (results_dir / "meetings" / "m1" / "meeting.json").write_text(
        json.dumps({"meeting_key": "m1", "event_date": "2026-07-07"}) + "\n"
    )
    (results_dir / "meetings" / "m1" / "chapters.json").write_text(
        json.dumps({"chapters": [{"title": "x"}]}) + "\n"
    )

    assert merge_results(db_path, results_dir) == 1

    merged = db.get_meeting(db.connect(db_path), "m1")
    assert merged["fetch_status"] == "fetched"
    assert merged["chapterize_status"] == "chapterized"


def test_process_one_uses_configured_production_llm(tmp_path: Path, monkeypatch) -> None:
    for name in (
        "COUNCIL_LLM_PROVIDER",
        "COUNCIL_LLM_MODEL",
        "COUNCIL_LLM_BASE_URL",
        "COUNCIL_LLM_API_KEY_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    db.update_meeting(
        conn,
        "m1",
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
        },
    )
    meeting_dir = tmp_path / "meetings" / "m1"
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "utterances-labeled.jsonl").write_text(
        '{"t0": 0, "t1": 1, "text": "Hello", "label": "speaker_0"}\n'
    )
    # status implies artifacts (reconcile downgrades otherwise): seed the files
    # the fetched/prepared/transcribed statuses claim exist.
    (meeting_dir / "audio.m4a").write_text("x")
    (meeting_dir / "captions-clean.jsonl").write_text("{}\n")
    (meeting_dir / "utterances.jsonl").write_text(
        '{"t0": 0, "t1": 1, "text": "Hello"}\n'
    )
    captured: list[dict[str, str | None]] = []

    def fake_name_speakers(_meeting, **kwargs):
        captured.append(kwargs)
        return meeting_dir / "utterances-named.jsonl"

    def fake_chapterize(_meeting, **kwargs):
        captured.append(kwargs)
        return meeting_dir / "chapters.json"

    monkeypatch.setattr(
        "pipeline.production.db.meeting_from_row",
        lambda row: Meeting(meeting_key=str(row["meeting_key"]), meeting_dir=meeting_dir),
    )
    monkeypatch.setattr("pipeline.production.name_speakers", fake_name_speakers)
    monkeypatch.setattr("pipeline.production.chapterize", fake_chapterize)
    monkeypatch.setattr("pipeline.production.MEETINGS_DIR", tmp_path / "meetings")

    assert process_one(db_path, "m1") == 0

    assert captured == [
        {
            "model": "gemini-3.8-flash",
            "llm_base_url": None,
            "llm_api_key_env": None,
        },
        {
            "model": "deepseek/deepseek-v4.1-flash",
            "llm_base_url": "https://openrouter.ai/api/v1",
            "llm_api_key_env": "OPENROUTER_API_KEY",
        },
    ]


def test_reconcile_refetches_missing_audio_only_when_transcript_is_missing(tmp_path: Path) -> None:
    conn = db.connect(tmp_path / "registry.db")
    done = {
        "fetch_status": "fetched",
        "transcribe_status": "transcribed",
        "name_speakers_status": "named",
        "chapterize_status": "chapterized",
    }
    for key in ("kept", "lost"):
        db.upsert_meeting(conn, {"meeting_key": key, "viebit_filename": key})
        db.update_meeting(conn, key, done)
    kept = tmp_path / "meetings" / "kept"
    kept.mkdir(parents=True)
    for name in ("utterances.jsonl", "utterances-labeled.jsonl", "utterances-named.jsonl"):
        (kept / name).write_text("{}\n")

    _reconcile_artifacts(conn, "kept", tmp_path / "meetings")
    _reconcile_artifacts(conn, "lost", tmp_path / "meetings")

    row = db.get_meeting(conn, "kept")
    assert (row["fetch_status"], row["transcribe_status"]) == ("fetched", "transcribed")
    assert row["chapterize_status"] == "pending"
    row = db.get_meeting(conn, "lost")
    assert (row["fetch_status"], row["transcribe_status"]) == ("pending", "pending")


def test_process_attempts_increment_reset_and_exclude_at_cap(tmp_path: Path, monkeypatch, capsys) -> None:
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "fail-me",
            "viebit_filename": "fail-me",
            "event_date": "2026-06-25T10:00:00",
        },
    )
    db.update_meeting(conn, "fail-me", {"process_attempts": 4})

    def fail_fetch(*_args, **_kwargs):
        raise RuntimeError("fetch exploded")

    monkeypatch.setattr("pipeline.production._stage_fetch", fail_fetch)

    result_json = tmp_path / "failed.json"
    assert process_one(db_path, "fail-me", result_json=result_json) == 0

    failed = json.loads(result_json.read_text())
    row = db.get_meeting(db.connect(db_path), "fail-me")
    assert row["process_attempts"] == 5
    assert failed["row"]["process_attempts"] == 5

    assert select_process_candidates(db.connect(db_path)) == []
    assert "fail-me(5)" in capsys.readouterr().err

    db.update_meeting(
        db.connect(db_path),
        "fail-me",
        {
            "fetch_status": "fetched",
            "prepare_status": "prepared",
            "transcribe_status": "transcribed",
            "diarize_status": "diarized",
            "name_speakers_status": "named",
            "chapterize_status": "chapterized",
        },
    )
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_args, **_kwargs: None)
    for name in (
        "_stage_fetch",
        "_stage_prepare",
        "_stage_transcribe_voxtral",
        "_stage_name_speakers",
        "_stage_chapterize",
    ):
        monkeypatch.setattr(f"pipeline.production.{name}", lambda *_args, **_kwargs: None)

    assert process_one(db_path, "fail-me", result_json=tmp_path / "success.json") == 0

    succeeded = json.loads((tmp_path / "success.json").read_text())
    row = db.get_meeting(db.connect(db_path), "fail-me")
    assert row["process_attempts"] == 0
    assert succeeded["row"]["process_attempts"] == 0


def test_process_one_captures_cost_on_success_and_failure(tmp_path: Path, monkeypatch, capsys) -> None:
    db_path = tmp_path / "registry.db"
    meetings_dir = tmp_path / "meetings"
    meeting_dir = meetings_dir / "m1"
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "transcribe-meta.json").write_text(json.dumps({"audio_duration_sec": 7200}) + "\n")
    (meeting_dir / "name-speakers-meta.json").write_text(json.dumps({"exact_cost_total": 0.04}) + "\n")
    (meeting_dir / "chapters.json").write_text(json.dumps({"exact_cost_usd": 0.02, "chapters": [{}]}) + "\n")
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    monkeypatch.setattr("pipeline.production.MEETINGS_DIR", meetings_dir)
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_args, **_kwargs: None)
    for name in (
        "_stage_fetch",
        "_stage_prepare",
        "_stage_transcribe_voxtral",
        "_stage_name_speakers",
        "_stage_chapterize",
    ):
        monkeypatch.setattr(f"pipeline.production.{name}", lambda *_args, **_kwargs: None)

    result_json = tmp_path / "success-cost.json"
    assert process_one(db_path, "m1", result_json=result_json) == 0

    row = db.get_meeting(db.connect(db_path), "m1")
    result = json.loads(result_json.read_text())
    assert row["cost_usd"] == 0.24
    assert result["row"]["cost_usd"] == 0.24
    assert "cost_usd=0.240000" in capsys.readouterr().out

    (meeting_dir / "name-speakers-meta.json").unlink()
    (meeting_dir / "name-speakers-chunk-1.json").write_text(json.dumps({"exact_cost_usd": 0.03}) + "\n")

    def fail_fetch(*_args, **_kwargs):
        raise RuntimeError("fetch exploded")

    monkeypatch.setattr("pipeline.production._stage_fetch", fail_fetch)

    assert process_one(db_path, "m1", result_json=tmp_path / "failed-cost.json") == 0
    failed = json.loads((tmp_path / "failed-cost.json").read_text())
    assert failed["row"]["cost_usd"] == 0.23
    assert db.get_meeting(db.connect(db_path), "m1")["cost_usd"] == 0.23


def test_voxtral_production_stage_writes_canonical_name_speakers_input(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("COUNCIL_VOXTRAL_MODE", "sync")
    monkeypatch.setattr("pipeline.transcribe.current_roster", lambda _date: [])
    monkeypatch.setattr(
        "pipeline.voxtral_prod._request_voxtral_transcription_with_backoff",
        lambda _audio, _model, _bias: (
            {
                "text": "Hello.",
                "segments": [
                    {"text": "Hello.", "start": 0.0, "end": 1.2, "speaker_id": "speaker_0"},
                ],
                "usage": {"prompt_audio_seconds": 1.2},
            },
            {"wall_clock_sec": 0.01, "http_status": 200, "attempts": 1},
        ),
    )
    meeting_dir = tmp_path / "meetings" / "m1"
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "audio.m4a").write_bytes(b"0" * 10_001)
    meeting = Meeting(meeting_key="m1", meeting_dir=meeting_dir, duration_seconds=2.0)

    output = transcribe(meeting, backend="voxtral")

    assert output == meeting_dir / "utterances.jsonl"
    assert read_jsonl(meeting_dir / "utterances.jsonl") == [{"t0": 0.0, "t1": 1.2, "text": "Hello."}]
    assert read_jsonl(meeting_dir / "utterances-labeled.jsonl")[0]["label"] == "speaker_0"
    assert (meeting_dir / "transcribe-meta.json").exists()
    assert not (meeting_dir / "utterances-voxtral.jsonl").exists()


def test_voxtral_parts_resume_existing_raw_json_and_delay_between_fresh_requests(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("VOXTRAL_INTER_CHUNK_DELAY_SEC", "0.25")
    sleeps: list[float] = []
    monkeypatch.setattr("pipeline.voxtral_prod.time.sleep", sleeps.append)
    (tmp_path / "voxtral-transcript-part-1.json").write_text(
        json.dumps(
            {
                "text": "One.",
                "segments": [{"text": "One.", "start": 0.0, "end": 1.0, "speaker_id": "speaker_0"}],
            }
        )
        + "\n"
    )
    calls: list[str] = []

    def fake_request(audio: Path, _model: str, _bias: list[str]):
        calls.append(audio.name)
        index = int(audio.stem.rsplit("-", 1)[-1])
        return (
            {
                "text": f"Part {index}.",
                "segments": [
                    {"text": f"Part {index}.", "start": 0.0, "end": 1.0, "speaker_id": "speaker_0"},
                ],
            },
            {"wall_clock_sec": 0.01, "http_status": 200, "attempts": 1},
        )

    parts = [
        {"index": 1, "path": tmp_path / "part-1.m4a", "offset_sec": 0.0, "speaker_suffix": ""},
        {"index": 2, "path": tmp_path / "part-2.m4a", "offset_sec": 10.0, "speaker_suffix": "_part2"},
        {"index": 3, "path": tmp_path / "part-3.m4a", "offset_sec": 20.0, "speaker_suffix": "_part3"},
    ]

    utterances, labeled, _merged, records = _transcribe_voxtral_parts_resumable(
        tmp_path,
        parts,
        "voxtral-mini-2602",
        [],
        fake_request,
    )

    assert calls == ["part-2.m4a", "part-3.m4a"]
    assert sleeps == [0.25]
    assert records[0]["reused_partial"] is True
    assert records[1]["reused_partial"] is False
    assert [row["t0"] for row in utterances] == [0.0, 10.0, 20.0]
    assert [row["label"] for row in labeled] == ["speaker_0", "speaker_0_part2", "speaker_0_part3"]


def test_process_one_persists_result_to_r2_when_configured(tmp_path: Path, monkeypatch) -> None:
    import subprocess as sp

    from pipeline import production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})

    calls: list[list[str]] = []
    monkeypatch.setattr(production.subprocess, "run", lambda args, **kw: calls.append(args) or sp.CompletedProcess(args, 0))
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example")

    def fail_fetch(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr("pipeline.production._stage_fetch", fail_fetch)
    result_json = tmp_path / "m1.json"
    process_one(db_path, "m1", result_json=result_json)

    # Even a FAILED run persists its result record (attempts must be durable).
    persist_calls = [c for c in calls if c[:2] == ["rclone", "copyto"]]
    assert len(persist_calls) == 1
    assert persist_calls[0][3].endswith("artifacts/m1/result.json")


def test_process_one_skips_r2_persist_without_config(tmp_path: Path, monkeypatch) -> None:
    from pipeline import production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    for name in ("R2_ACCESS_KEY_ID", "RCLONE_CONFIG_R2_TYPE"):
        monkeypatch.delenv(name, raising=False)

    calls: list[list[str]] = []
    monkeypatch.setattr(production.subprocess, "run", lambda args, **kw: calls.append(args))

    def fail_fetch(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr("pipeline.production._stage_fetch", fail_fetch)
    process_one(db_path, "m1", result_json=tmp_path / "m1.json")

    assert not [c for c in calls if c and c[0] == "rclone"]


def test_merge_results_skips_results_for_unknown_meetings(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "registry.db"
    db.connect(db_path)
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "ghost.json").write_text(
        json.dumps({"meeting_key": "ghost", "row": {"meeting_key": "ghost", "fetch_status": "fetched"}}) + "\n"
    )

    assert merge_results(db_path, results_dir) == 0
    assert "unknown meeting ghost" in capsys.readouterr().err


def test_verify_run_results_flags_missing_result(tmp_path: Path) -> None:
    from pipeline.production import verify_run_results

    results_dir = tmp_path / "results"
    (results_dir / "artifacts" / "m1").mkdir(parents=True)
    (results_dir / "artifacts" / "m1" / "result.json").write_text(
        json.dumps({"meeting_key": "m1", "status": "complete", "row": {"meeting_key": "m1"}}) + "\n"
    )
    matrix = json.dumps({"include": [{"meeting_key": "m1"}, {"meeting_key": "m2"}]})

    problems = verify_run_results(results_dir, matrix)

    assert problems == ["m2: no result record found"]
    assert verify_run_results(results_dir, json.dumps({"include": [{"meeting_key": "m1"}]})) == []


def test_pull_export_inputs_fetches_only_unpublished_chapterized(tmp_path: Path, monkeypatch) -> None:
    import subprocess as sp

    from pipeline import production
    from pipeline import export_site

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    for key, title, published in (
        ("m-pub", "Committee on Finance", True),
        ("m-new", "Committee on Aging", False),
    ):
        db.upsert_meeting(
            conn,
            {
                "meeting_key": key,
                "viebit_filename": key,
                "event_date": "2026-07-07T00:00:00",
                "event_time": "10:00 AM",
                "body_name": title,
            },
        )
        db.update_meeting(conn, key, {"transcribe_status": "transcribed", "name_speakers_status": "named", "chapterize_status": "chapterized"})

    site_dir = tmp_path / "site-data"
    site_dir.mkdir()
    (site_dir / "2026-07-07-1000-am-committee-on-finance.json").write_text("{}")
    monkeypatch.setattr(export_site, "SITE_DATA_DIR", site_dir)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example")

    calls: list[list[str]] = []

    def fake_rclone(args, **_kw):
        calls.append(args)
        # A successful pull materializes the export inputs locally.
        dest = Path(args[3])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "chapters.json").write_text("{}")
        return sp.CompletedProcess(args, 0)

    monkeypatch.setattr(production.subprocess, "run", fake_rclone)

    pulled = production.pull_export_inputs(db_path, tmp_path / "meetings")

    assert pulled == ["m-new"]
    assert len(calls) == 1
    assert "artifacts/m-new" in calls[0][2]


def test_pull_export_inputs_skips_and_reports_meeting_with_no_artifacts(tmp_path: Path, monkeypatch) -> None:
    import subprocess as sp

    from pipeline import export_site, production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "m-lost",
            "viebit_filename": "m-lost",
            "event_date": "2026-07-07T00:00:00",
            "event_time": "10:00 AM",
            "body_name": "Committee on Aging",
        },
    )
    db.update_meeting(conn, "m-lost", {"transcribe_status": "transcribed", "name_speakers_status": "named", "chapterize_status": "chapterized"})
    monkeypatch.setattr(export_site, "SITE_DATA_DIR", tmp_path / "site-data")
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example")
    # rclone "succeeds" but transfers nothing (the prefix is empty on R2).
    monkeypatch.setattr(production.subprocess, "run", lambda args, **kw: sp.CompletedProcess(args, 0))

    pulled = production.pull_export_inputs(db_path, tmp_path / "meetings")

    # The blocked meeting is skipped, not fatal, and is reported for a human.
    assert pulled == []
    assert (tmp_path / "export-blocked.txt").read_text().splitlines() == ["m-lost"]


def test_reset_meeting_clears_state_and_deletes_durable_records(tmp_path: Path, monkeypatch) -> None:
    import subprocess as sp

    from pipeline import export_site, production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(
        conn,
        {
            "meeting_key": "m1",
            "viebit_filename": "m1",
            "event_date": "2026-07-07T00:00:00",
            "event_time": "10:00 AM",
            "body_name": "Committee on Aging",
        },
    )
    db.update_meeting(
        conn,
        "m1",
        {
            "fetch_status": "fetched",
            "transcribe_status": "transcribed",
            "chapterize_status": "chapterized",
            "process_attempts": 5,
            "last_error": "boom",
        },
    )
    site_dir = tmp_path / "site-data"
    site_dir.mkdir()
    page = site_dir / "2026-07-07-1000-am-committee-on-aging.json"
    page.write_text("{}")
    monkeypatch.setattr(export_site, "SITE_DATA_DIR", site_dir)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example")

    calls: list[list[str]] = []
    monkeypatch.setattr(production.subprocess, "run", lambda args, **kw: calls.append(args) or sp.CompletedProcess(args, 0))

    production.reset_meeting("m1", db_path)

    row = db.get_meeting(db.connect(db_path), "m1")
    assert row["chapterize_status"] == "stubbed"
    assert row["process_attempts"] == 0
    assert row["last_error"] is None
    assert not page.exists()
    assert calls[0][:2] == ["rclone", "deletefile"]
    assert calls[0][2].endswith("artifacts/m1/result.json")


def test_pull_export_inputs_ignores_metadata_less_recordings(tmp_path: Path, monkeypatch) -> None:
    # A chapterized viebit-only row with no Legistar metadata is deliberately
    # unpublished; the pull step must share export's publishability predicate
    # and leave it alone instead of demanding artifacts for it.
    from pipeline import production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "zombie", "viebit_filename": "zombie"})
    db.update_meeting(
        conn,
        "zombie",
        {"transcribe_status": "transcribed", "name_speakers_status": "named", "chapterize_status": "chapterized"},
    )
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "s")
    monkeypatch.setenv("R2_ENDPOINT", "https://r2.example")
    monkeypatch.setattr(
        production.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rclone must not run"))
    )

    assert production.pull_export_inputs(db_path, tmp_path / "meetings") == []


def test_cost_includes_estimated_llm_charges_and_verification(tmp_path, monkeypatch):
    from pipeline import production
    conn = db.connect(tmp_path / "registry.db")
    db.upsert_meeting(conn, {"meeting_key": "cost-mixed", "viebit_filename": "cost-mixed"})
    monkeypatch.setattr(production, "MEETINGS_DIR", tmp_path)
    d = tmp_path / "cost-mixed"
    d.mkdir()
    (d / "transcribe-meta.json").write_text(json.dumps({"audio_duration_sec": 3600, "mode": "sync"}))
    (d / "name-speakers-meta.json").write_text(json.dumps({
        "exact_cost_total": 0.02, "estimated_cost_usd": 0.03,
        "chunk_records": [{"exact_cost_usd": 0.02}]}))
    (d / "chapters.json").write_text(json.dumps({"exact_cost_usd": None, "estimated_cost_usd": 0.04}))
    assert production._calculate_meeting_cost(db.get_meeting(conn, "cost-mixed")) == pytest.approx(0.25)
    # A failure before final naming metadata still counts completed chunks.
    (d / "name-speakers-meta.json").unlink()
    (d / "name-speakers-chunk-1.json").write_text(json.dumps({"estimated_cost_usd": 0.01}))
    assert production._calculate_meeting_cost(db.get_meeting(conn, "cost-mixed")) == pytest.approx(0.23)


@pytest.mark.parametrize(("days_ago", "expected"), [(0, "pending"), (10, "failed")])
def test_process_one_waits_for_unposted_video_only_within_grace(
    tmp_path: Path, monkeypatch, days_ago: int, expected: str
) -> None:
    from datetime import datetime, timedelta, timezone

    from pipeline.viebit import ViebitVideoNotReady

    held = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%dT00:00:00")
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1", "event_date": held})
    monkeypatch.setattr("pipeline.production.MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_args, **_kwargs: None)

    def not_posted(*_args, **_kwargs):
        raise ViebitVideoNotReady("could not resolve viebit hash for m1")

    monkeypatch.setattr("pipeline.production._stage_fetch", not_posted)

    result_json = tmp_path / "result.json"
    code = process_one(db_path, "m1", result_json=result_json, fail_on_error=True)

    assert json.loads(result_json.read_text())["status"] == expected
    assert code == (0 if expected == "pending" else 1)
    assert db.get_meeting(db.connect(db_path), "m1")["process_attempts"] == (0 if expected == "pending" else 1)


@pytest.mark.parametrize(("status", "expected"), [(403, "pending"), (404, "failed")])
def test_process_one_waits_for_an_agenda_only_while_its_host_is_down(
    tmp_path: Path, monkeypatch, status: int, expected: str
) -> None:
    import subprocess
    from contextlib import contextmanager
    from types import SimpleNamespace

    from pipeline import production

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1", "event_date": "2026-10-21T10:00:00"})
    monkeypatch.setattr("pipeline.production.MEETINGS_DIR", tmp_path / "meetings")
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_a, **_k: None)

    def refused(*_a, **_k):
        raise subprocess.CalledProcessError(22, "curl")

    @contextmanager
    def answer(*_a, **_k):
        yield SimpleNamespace(status_code=status)

    monkeypatch.setattr("pipeline.production._download", refused)
    monkeypatch.setattr("pipeline.production.httpx.stream", answer)
    monkeypatch.setattr(
        "pipeline.production._stage_fetch",
        lambda *_a, **_k: production._download_agenda("https://agenda.example/a.pdf", tmp_path / "agenda.pdf"),
    )

    result_json = tmp_path / "result.json"
    code = process_one(db_path, "m1", result_json=result_json, fail_on_error=True)

    row = db.get_meeting(db.connect(db_path), "m1")
    assert json.loads(result_json.read_text())["status"] == expected
    assert code == (0 if expected == "pending" else 1)
    assert row["process_attempts"] == (0 if expected == "pending" else 1)
    assert row["last_error"].startswith(production.SOURCE_WAIT_PREFIX) == (expected == "pending")


@pytest.mark.parametrize("interrupt", ["keyboard", "sigterm"])
def test_process_one_counts_job_timeout_interrupt_as_failed_attempt(tmp_path: Path, monkeypatch, interrupt) -> None:
    import os
    import signal

    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1", "event_date": "2026-10-21T10:00:00"})
    db.update_meeting(conn, "m1", {"process_attempts": 4})
    monkeypatch.setattr("pipeline.production._reconcile_artifacts", lambda *_a, **_k: None)
    monkeypatch.setattr("pipeline.production._persist_result_to_r2", lambda *_a, **_k: True)

    def timed_out_fetch(*_a, **_k):
        if interrupt == "sigterm":
            os.kill(os.getpid(), signal.SIGTERM)
        raise KeyboardInterrupt

    monkeypatch.setattr("pipeline.production._stage_fetch", timed_out_fetch)
    result_json = tmp_path / "result.json"
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    with pytest.raises(KeyboardInterrupt):
        process_one(db_path, "m1", result_json=result_json, fail_on_error=True)

    assert signal.getsignal(signal.SIGTERM) is previous_sigterm
    row = db.get_meeting(db.connect(db_path), "m1")
    result = json.loads(result_json.read_text())
    assert result["status"] == "failed"
    assert result["error"].startswith("KeyboardInterrupt")
    assert row["process_attempts"] == 5
    assert result["row"]["process_attempts"] == 5
    # At the cap the meeting is no longer selected, so it cannot loop forever.
    assert select_process_candidates(db.connect(db_path)) == []


def test_discovery_selects_nothing_once_daily_budget_is_spent(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("COUNCIL_DAILY_BUDGET_USD", raising=False)
    db_path = tmp_path / "registry.db"
    conn = db.connect(db_path)
    db.upsert_meeting(conn, {"meeting_key": "done", "viebit_filename": "done", "event_date": "2026-10-20T10:00:00"})
    db.upsert_meeting(conn, {"meeting_key": "next", "viebit_filename": "next", "event_date": "2026-10-21T10:00:00"})
    db.update_meeting(conn, "done", {"cost_usd": 1.0})
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    row = dict(db.get_meeting(conn, "done"))
    row.update({"cost_usd": 15.5, "process_attempts": 0})
    (results_dir / "done.json").write_text(json.dumps({"meeting_key": "done", "row": row}) + "\n")

    assert json.loads(pending_matrix_json(conn))["include"]
    assert merge_results(db_path, results_dir) == 1
    assert merge_results(db_path, results_dir) == 1  # re-merge books no new spend

    conn = db.connect(db_path)
    from pipeline.preflight import spend_for_day

    assert spend_for_day(conn) == 14.5
    assert json.loads(pending_matrix_json(conn))["include"]  # $14.50 < $15
    db.update_meeting(conn, "done", {"cost_usd": 1.0})
    assert merge_results(db_path, results_dir) == 1  # cost rises again by $14.50
    conn = db.connect(db_path)
    assert spend_for_day(conn) == 29.0
    assert json.loads(pending_matrix_json(conn)) == {"include": []}
    assert "reached the $15.00 budget" in capsys.readouterr().err
    monkeypatch.setenv("COUNCIL_DAILY_BUDGET_USD", "50")
    assert json.loads(pending_matrix_json(conn))["include"]


def test_meeting_cost_counts_a_saved_chapter_first_pass(tmp_path: Path, monkeypatch) -> None:
    from pipeline import production
    from pipeline.chapterize import FIRST_PASS_CHECKPOINT

    monkeypatch.setattr(production, "MEETINGS_DIR", tmp_path)
    conn = db.connect(tmp_path / "registry.db")
    db.upsert_meeting(conn, {"meeting_key": "m1", "viebit_filename": "m1"})
    (tmp_path / "m1").mkdir()
    (tmp_path / "m1" / FIRST_PASS_CHECKPOINT).write_text(json.dumps({"estimated_cost_usd": 0.07}) + "\n")
    assert production._calculate_meeting_cost(db.get_meeting(conn, "m1")) == 0.07
    (tmp_path / "m1" / "chapters.json").write_text(json.dumps({"estimated_cost_usd": 0.12, "chapters": []}) + "\n")
    assert production._calculate_meeting_cost(db.get_meeting(conn, "m1")) == 0.12


def test_meetings_held_after_the_last_roster_confirmation_wait(tmp_path: Path, monkeypatch, capsys) -> None:
    from pipeline import roster

    monkeypatch.setattr(roster, "MEMBERSHIP_CACHE", tmp_path / "members.json")
    roster.MEMBERSHIP_CACHE.write_text(json.dumps({"verified_at": "2026-07-02T12:00:00+00:00", "rows": []}))
    conn = db.connect(tmp_path / "registry.db")
    for key, day in (("before", "2026-07-01"), ("after", "2026-07-03"), ("after-named", "2026-07-03")):
        db.upsert_meeting(
            conn,
            {"meeting_key": key, "viebit_filename": key, "event_date": f"{day}T00:00:00", "event_time": "10:00 AM"},
        )
    db.update_meeting(conn, "after-named", {"name_speakers_status": "named"})

    matrix = json.loads(pending_matrix_json(conn))

    assert sorted(item["meeting_key"] for item in matrix["include"]) == ["after-named", "before"]
    assert "after" in capsys.readouterr().err
