from __future__ import annotations

import json

import pytest

from pipeline.artifacts import read_json, read_jsonl
from pipeline.models import Meeting
from pipeline.speakers import (
    _apply_candidate_org_anchors,
    _apply_name_spelling_anchors,
    _extract_label_mapping_records,
    _extract_label_range_overrides,
    _spelling_anchor_sets,
    join_label_mappings,
    name_speakers_meeting,
)


def test_extract_label_mapping_schema_normalizes_public_witnesses() -> None:
    mappings = _extract_label_mapping_records(
        {
            "labels": [
                {
                    "label": "SPK_00",
                    "name": "Jane Doe",
                    "role": "public witness",
                    "org": "Transit Riders",
                    "confidence": "high",
                }
            ]
        }
    )

    assert mappings == [
        {
            "label": "SPK_00",
            "name": "Jane Doe",
            "speaker": "Member of the Public - Jane Doe",
            "role": "public witness",
            "org": "Transit Riders",
            "confidence": 0.9,
            "confidence_label": "high",
            "reason": "",
        }
    ]


def test_extract_label_mapping_unwraps_single_object_list_response() -> None:
    mappings = _extract_label_mapping_records(
        [
            {
                "labels": [
                    {
                        "label": "A",
                        "name": "Julie Menin",
                        "role": "Council Member",
                        "confidence": "high",
                    }
                ]
            }
        ]
    )
    overrides = _extract_label_range_overrides(
        [
            {
                "range_overrides": [
                    {
                        "start_index": 2,
                        "end_index": 3,
                        "name": "Council Staff",
                        "confidence": "medium",
                    }
                ]
            }
        ]
    )

    assert mappings[0]["label"] == "A"
    assert mappings[0]["speaker"] == "Julie Menin"
    assert overrides[0]["speaker"] == "Council Staff"


def test_join_label_mappings_preserves_named_utterance_schema_and_overrides() -> None:
    utterances = [
        {"t0": 0.0, "t1": 1.0, "text": "hello", "label": "SPK_00"},
        {"t0": 1.0, "t1": 2.0, "text": "roll call name", "label": "SPK_00"},
        {"t0": 2.0, "t1": 3.0, "text": "answer", "label": "SPK_01"},
    ]
    mappings = _extract_label_mapping_records(
        {
            "labels": [
                {"label": "SPK_00", "name": "Council Staff", "role": "Clerk", "confidence": "medium"},
                {"label": "SPK_01", "name": "Julie Menin", "role": "Council Member", "confidence": 0.8},
            ]
        }
    )
    overrides = _extract_label_range_overrides(
        {
            "range_overrides": [
                {
                    "start_index": 1,
                    "end_index": 1,
                    "name": "Selvena N. Brooks-Powers",
                    "role": "Council Member",
                    "confidence": "high",
                }
            ]
        }
    )

    named = join_label_mappings(utterances, mappings, overrides)

    assert [set(row) for row in named] == [
        {"t0", "t1", "text", "speaker", "confidence"},
        {"t0", "t1", "text", "speaker", "confidence"},
        {"t0", "t1", "text", "speaker", "confidence"},
    ]
    assert [row["speaker"] for row in named] == [
        "Council Staff",
        "Selvena N. Brooks-Powers",
        "Julie Menin",
    ]
    assert [row["confidence"] for row in named] == [0.65, 0.9, 0.8]


def test_name_spelling_anchors_snap_roster_and_legistar_names_without_public_names(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "pipeline.speakers.current_roster",
        lambda _date: [{"name": "Julie Menin"}],
    )
    (tmp_path / "official-transcript.txt").write_text(
        """
        A P P E A R A N C E S

        Margaret Forgione
        First Deputy Commissioner NYC Department of Transportation
        """
    )
    meeting = Meeting(
        meeting_key="m1",
        meeting_dir=tmp_path,
        event_date="2025-04-23",
    )
    named = [
        {"t0": 0.0, "t1": 1.0, "text": "hello", "speaker": "Julie Menon", "confidence": 0.8},
        {"t0": 1.0, "t1": 2.0, "text": "hello", "speaker": "Margaret Forgioni", "confidence": 0.8},
        {"t0": 2.0, "t1": 3.0, "text": "hello", "speaker": "Member of the Public - Sarah Lind", "confidence": 0.8},
    ]

    name_anchors, _, _ = _spelling_anchor_sets(meeting)
    corrections = _apply_name_spelling_anchors(named, name_anchors)

    assert [row["speaker"] for row in named] == [
        "Julie Menin",
        "Margaret Forgione",
        "Member of the Public - Sarah Lind",
    ]
    assert [(item["before"], item["after"]) for item in corrections] == [
        ("Julie Menon", "Julie Menin"),
        ("Margaret Forgioni", "Margaret Forgione"),
    ]


def test_org_spelling_anchors_snap_short_org_hints() -> None:
    candidates = [{"id": "v001", "role_org_hint": "New York City Department of Transportion"}]

    corrections = _apply_candidate_org_anchors(candidates, ["New York City Department of Transportation"])

    assert candidates[0]["role_org_hint"] == "New York City Department of Transportation"
    assert corrections == [
        {
            "id": "v001",
            "before": "New York City Department of Transportion",
            "after": "New York City Department of Transportation",
            "confidence": "deterministic-anchor",
            "method": "org_fuzzy_match",
        }
    ]


def test_name_speakers_reuses_valid_cached_output_without_paid_call(tmp_path, monkeypatch) -> None:
    output = tmp_path / "utterances-named.jsonl"
    output.write_text(json.dumps({"t0": 0.0, "t1": 1.0, "text": "Hello", "speaker": "Speaker"}) + "\n")
    (tmp_path / "name-speakers-meta.json").write_text(json.dumps({"model": "cached", "mode": "label_mapping"}) + "\n")
    meeting = Meeting(meeting_key="m1", meeting_dir=tmp_path)

    def fail_generate_json(*_args, **_kwargs):
        raise AssertionError("cache hit should not call the naming LLM")

    monkeypatch.setattr("pipeline.speakers.generate_json", fail_generate_json)

    assert name_speakers_meeting(meeting, write_runlog=False) == output


def test_name_speakers_reuses_chunk_checkpoint_without_paid_call(tmp_path, monkeypatch) -> None:
    (tmp_path / "utterances-labeled.jsonl").write_text(
        '{"t0": 0, "t1": 1, "text": "First", "label": "A"}\n'
        '{"t0": 1, "t1": 2, "text": "Second", "label": "B"}\n'
    )
    (tmp_path / "name-speakers-chunk-1.json").write_text(
        json.dumps(
            {
                "chunk": 1,
                "labels": ["A", "B"],
                "elapsed_sec": 1.5,
                "usage": {"promptTokenCount": 10},
                "estimated_cost_usd": 0.01,
                "mappings": [
                    {"label": "A", "speaker": "Council Staff", "confidence": 0.65},
                    {"label": "B", "speaker": "UNKNOWN", "confidence": 0.2},
                ],
                "range_overrides": [],
            }
        )
        + "\n"
    )
    meeting = Meeting(meeting_key="m1", meeting_dir=tmp_path)
    monkeypatch.setattr("pipeline.speakers.current_roster", lambda _date: [])
    monkeypatch.setattr("pipeline.speakers.roster_csv_for_prompt", lambda _date: "name,district\n")

    def fail_generate_json(*_args, **_kwargs):
        raise AssertionError("cached chunk should not call the naming LLM")

    monkeypatch.setattr("pipeline.speakers.generate_json", fail_generate_json)

    assert name_speakers_meeting(meeting, verification_model=None, write_runlog=False) == (
        tmp_path / "utterances-named.jsonl"
    )
    assert [row["speaker"] for row in read_jsonl(tmp_path / "utterances-named.jsonl")] == ["Council Staff", "UNKNOWN"]
    meta = read_json(tmp_path / "name-speakers-meta.json")
    assert meta["chunk_records"][0]["mappings"][0]["speaker"] == "Council Staff"
    assert meta["verified"] is False


def test_name_speakers_keeps_output_when_verification_fails(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COUNCIL_GROUNDED_VERIFICATION", "1")
    monkeypatch.setattr("pipeline.speakers.current_roster", lambda _date: [])
    monkeypatch.setattr("pipeline.speakers.roster_csv_for_prompt", lambda _date: "name,district\n")
    (tmp_path / "utterances-labeled.jsonl").write_text(
        '{"t0": 0, "t1": 1, "text": "My name is Jane Doe.", "label": "A"}\n'
    )
    meeting = Meeting(meeting_key="m1", meeting_dir=tmp_path)
    calls = 0

    def fake_generate_json(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return (
                {"labels": [{"label": "A", "name": "Jane Doe", "role": "public witness", "confidence": "high"}]},
                {"elapsed_sec": 0.1, "usage": {"promptTokenCount": 8}, "estimated_cost_usd": 0.01},
            )
        raise RuntimeError("verification unavailable")

    monkeypatch.setattr("pipeline.speakers.generate_json", fake_generate_json)
    monkeypatch.setattr("pipeline.speakers.generate_grounded_research", fake_generate_json)

    assert name_speakers_meeting(meeting, write_runlog=False) == (tmp_path / "utterances-named.jsonl")

    assert calls == 2
    assert read_jsonl(tmp_path / "utterances-named.jsonl")[0]["speaker"] == "Member of the Public - Jane Doe"
    assert (tmp_path / "name-speakers-chunk-1.json").exists()
    meta = read_json(tmp_path / "name-speakers-meta.json")
    assert meta["verified"] is False
    # Grounded-mode errors record the exception type only (messages can echo grounded content).
    assert meta["verification_error"] == "Verification batch 1: RuntimeError"


def test_naming_response_failure_recovers_and_keeps_both_costs(monkeypatch):
    from pipeline import speakers
    calls = []
    def generate(prompt, model, **kwargs):
        calls.append(model)
        if len(calls) > 1:
            assert kwargs['api_key_env'] == 'OPENROUTER_API_KEY'
            assert kwargs['base_url'] == 'https://openrouter.ai/api/v1'
        if len(calls) == 1:
            return {'labels': []}, {'model': model, 'estimated_cost_usd': 0.002, 'exact_cost_usd': 0.002}
        return {'labels': [{'label': 'a', 'name': 'Council Staff'}]}, {'model': model, 'estimated_cost_usd': 0.03, 'exact_cost_usd': 0.03}
    monkeypatch.setattr(speakers, 'generate_json', generate)
    result, meta = speakers._generate_label_mapping('evidence', ['a'], model='gemini-3.8-flash', base_url=None)
    assert calls == ['gemini-3.8-flash', 'deepseek/deepseek-v4-pro']
    assert meta['exact_cost_usd'] == 0.032
    assert meta['fallback_from'] == calls[0]
    assert result['labels'][0]['name'] == 'Council Staff'


def test_verification_requires_search_sources_and_keeps_usage(monkeypatch, tmp_path):
    from pipeline import speakers as s
    monkeypatch.setenv('COUNCIL_GROUNDED_VERIFICATION', '1')
    monkeypatch.setattr(s, '_spelling_anchor_sets', lambda m: ([], [], {}))
    monkeypatch.setattr(s, '_verification_candidates', lambda *a: [
        {'id':'v001','speaker':'Member of the Public - Jann Doe', 'name':'Jann Doe', 'role_org_hint':'Transit Org', 'quote_snippet':'My name is Jann Doe.'}])
    monkeypatch.setattr(s, '_apply_candidate_org_anchors', lambda *a: [])
    payload = {'results':[{'id':'v001','corrected_speaker':'Member of the Public - Jane Doe','confidence':'high','source_urls':['https://example.org/staff']}]}
    meta = {'estimated_cost_usd':.01}
    monkeypatch.setattr(s, 'generate_json', lambda *a, **k: (payload, {'estimated_cost_usd':.002}))
    research = {'text': 'Jane Doe works at Transit Org.', 'sources': []}
    monkeypatch.setattr(s, 'generate_grounded_research', lambda *a, **k: (dict(research), dict(meta)))
    meeting = Meeting(meeting_key='m1', meeting_dir=tmp_path)
    named = [{'speaker':'Member of the Public - Jann Doe'}]
    result, usage = s._verify_non_roster_speakers(named, meeting)
    assert named[0]['speaker'].endswith('Jann Doe')
    assert result['errors'] and usage['estimated_cost_usd'] == .01
    research['sources'] = [{'uri':'https://example.org/staff'}]
    result, usage = s._verify_non_roster_speakers(named, meeting)
    assert named[0]['speaker'].endswith('Jane Doe')
    assert not result.get('errors')
    assert usage['estimated_cost_usd'] == .012


def test_verification_does_not_erase_spoken_name_parts():
    from pipeline.speakers import _corrected_speaker
    assert _corrected_speaker({'speaker': 'Member of the Public - Christian Bear Lopez'},
                              {'corrected_speaker': 'Member of the Public - Christian Lopez'}) is None
    assert _corrected_speaker({'speaker': 'Member of the Public - Lex Atham Singh'},
                              {'corrected_speaker': 'Member of the Public - Lex Uttamsingh'}) == 'Member of the Public - Lex Uttamsingh'


def test_grounded_verification_is_off_by_default_and_anchors_still_apply(monkeypatch, tmp_path):
    from pipeline import speakers as s
    monkeypatch.delenv('COUNCIL_GROUNDED_VERIFICATION', raising=False)
    monkeypatch.setattr(s, 'current_roster', lambda _date: [{'name': 'Julie Menin'}])

    def no_call(*_a, **_k):
        raise AssertionError('no verification LLM call when grounding is disabled')

    monkeypatch.setattr(s, 'generate_grounded_research', no_call)
    monkeypatch.setattr(s, 'generate_json', no_call)
    named = [{'speaker': 'Julie Menon', 'text': 'Thank you.'},
             {'speaker': 'Member of the Public - Jann Doe', 'text': 'My name is Jann Doe.'}]
    result, usage = s._verify_non_roster_speakers(named, Meeting(meeting_key='m1', meeting_dir=tmp_path))
    assert result['llm_skipped_reason'] == 'grounded_verification_disabled'
    assert named[0]['speaker'] == 'Julie Menin'
    assert named[1]['speaker'] == 'Member of the Public - Jann Doe'
    assert usage['estimated_cost_usd'] == 0.0


def test_grounded_verification_persists_counts_only(monkeypatch, tmp_path):
    from pipeline import speakers as s
    monkeypatch.setenv('COUNCIL_GROUNDED_VERIFICATION', '1')
    monkeypatch.setattr(s, 'current_roster', lambda _date: [])
    monkeypatch.setattr(s, 'roster_csv_for_prompt', lambda _date: 'name,district\n')
    (tmp_path / 'utterances-labeled.jsonl').write_text(
        '{"t0": 0, "t1": 1, "text": "My name is Jann Doe from Transit Org.", "label": "A"}\n'
    )
    research_text = 'SECRET-RESEARCH Jane Doe is director at Transit Org.'
    url = 'https://grounded.example/staff/jane-doe'
    calls = 0

    def fake_generate_json(*_a, **_k):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ({'labels': [{'label': 'A', 'name': 'Jann Doe', 'role': 'public witness', 'confidence': 'high'}]},
                    {'elapsed_sec': 0.1, 'usage': {}, 'estimated_cost_usd': 0.01})
        return ({'results': [{'id': 'v001', 'corrected_speaker': 'Member of the Public - Jane Doe', 'confidence': 'high',
                              'evidence': research_text, 'source_urls': [url]}]},
                {'elapsed_sec': 0.1, 'usage': {}, 'estimated_cost_usd': 0.002})

    monkeypatch.setattr(s, 'generate_json', fake_generate_json)
    monkeypatch.setattr(s, 'generate_grounded_research', lambda *a, **k: (
        {'text': research_text, 'sources': [{'title': 'Staff', 'uri': url}]},
        {'elapsed_sec': 0.1, 'usage': {}, 'estimated_cost_usd': 0.003,
         'grounding': {'web_search_query_count': 2, 'grounding_chunk_count': 1}}))

    name_speakers_meeting(Meeting(meeting_key='m1', meeting_dir=tmp_path), write_runlog=True)

    assert read_jsonl(tmp_path / 'utterances-named.jsonl')[0]['speaker'] == 'Member of the Public - Jane Doe'
    meta = read_json(tmp_path / 'name-speakers-meta.json')
    assert meta['verification']['grounding_batches'] == [{'web_search_query_count': 2, 'grounding_chunk_count': 1}]
    assert meta['verification']['search_query_count'] == 2
    for path in tmp_path.iterdir():
        text = path.read_text()
        assert 'SECRET-RESEARCH' not in text and 'grounded.example' not in text, path.name


def test_verification_rejects_corrections_that_change_the_person():
    from pipeline.speakers import _corrected_speaker, _is_close_name_correction
    assert not _is_close_name_correction('Member of the Public - John Lee', 'Member of the Public - John Liu')
    assert not _is_close_name_correction('Member of the Public - John Lee', 'Member of the Public - Julie Menin')
    assert _is_close_name_correction('Member of the Public - Jann Doe', 'Member of the Public - Jane Doe')
    assert _is_close_name_correction('Member of the Public - Jeanne Ryan', 'Member of the Public - Jean Ryan')
    assert _is_close_name_correction('Member of the Public - Lex Atham Singh', 'Member of the Public - Lex Uttamsingh')
    # The public-witness prefix survives a correction returned in official style.
    assert _corrected_speaker({'speaker': 'Member of the Public - Jann Doe'},
                              {'corrected_speaker': 'Jane Doe'}) == 'Member of the Public - Jane Doe'


def test_non_grounded_verification_applies_only_close_respellings(monkeypatch, tmp_path):
    from pipeline import speakers as s
    monkeypatch.setattr(s, '_spelling_anchor_sets', lambda m: ([], [], {}))
    monkeypatch.setattr(s, '_apply_candidate_org_anchors', lambda *a: [])
    monkeypatch.setattr(s, '_verification_candidates', lambda *a: [
        {'id': 'v001', 'speaker': 'Member of the Public - John Lee', 'name': 'John Lee', 'role_org_hint': '', 'quote_snippet': ''},
        {'id': 'v002', 'speaker': 'Member of the Public - Jann Doe', 'name': 'Jann Doe', 'role_org_hint': '', 'quote_snippet': ''}])
    payload = {'results': [
        {'id': 'v001', 'corrected_speaker': 'Julie Menin', 'confidence': 'high', 'source_urls': ['https://x.example']},
        {'id': 'v002', 'corrected_speaker': 'Jane Doe', 'confidence': 'high', 'source_urls': ['https://x.example']}]}
    monkeypatch.setattr(s, 'generate_json', lambda *a, **k: (payload, {'estimated_cost_usd': 0.001}))
    named = [{'speaker': 'Member of the Public - John Lee'}, {'speaker': 'Member of the Public - Jann Doe'}]
    result, _usage = s._verify_non_roster_speakers(
        named, Meeting(meeting_key='m1', meeting_dir=tmp_path), base_url='https://openrouter.ai/api/v1', api_key='k')
    assert [row['speaker'] for row in named] == ['Member of the Public - John Lee', 'Member of the Public - Jane Doe']
    assert result['rejected_corrections'][0]['after'] == 'Member of the Public - Julie Menin'


def test_naming_keeps_the_labels_two_incomplete_answers_cover(monkeypatch):
    from pipeline import speakers as s
    answers = {}
    monkeypatch.setattr(s, 'generate_json', lambda _prompt, model, **_k: (
        {'labels': [{'label': label, 'name': name} for label, name in answers[model].items()]}, {}))

    def name_labels():
        result, _meta = s._generate_label_mapping('p', ['A', 'B', 'C'], model='gemini-3.8-flash', base_url=None)
        return {record['label']: record['speaker'] for record in s._extract_label_mapping_records(result)}

    answers.update({'gemini-3.8-flash': {'A': 'Julie Menin'}, 'deepseek/deepseek-v4-pro': {'A': 'Julie Menin', 'B': 'Gale A. Brewer'}})
    assert name_labels() == {'A': 'Julie Menin', 'B': 'Gale A. Brewer'}
    answers['gemini-3.8-flash'] = {'C': 'Chi Osse'}
    assert set(name_labels()) == {'A', 'B', 'C'}
    # Next to nothing named is still a failure.
    answers.update({'gemini-3.8-flash': {}, 'deepseek/deepseek-v4-pro': {'A': 'Julie Menin'}})
    with pytest.raises(RuntimeError, match='incomplete'):
        name_labels()


def test_verification_ignores_corrections_citing_a_page_the_search_did_not_return(monkeypatch, tmp_path):
    from pipeline import speakers as s
    monkeypatch.setenv('COUNCIL_GROUNDED_VERIFICATION', '1')
    monkeypatch.setattr(s, '_spelling_anchor_sets', lambda m: ([], [], {}))
    monkeypatch.setattr(s, '_verification_candidates', lambda *a: [
        {'id': 'v001', 'speaker': 'Member of the Public - Jann Doe', 'name': 'Jann Doe', 'role_org_hint': '', 'quote_snippet': ''}])
    monkeypatch.setattr(s, 'generate_grounded_research', lambda *a, **k: (
        {'text': 'x', 'sources': [{'title': 'transit.example', 'uri': 'https://vertexaisearch.cloud.google.com/redirect/abc'}]}, {}))
    correction = {'id': 'v001', 'corrected_speaker': 'Member of the Public - Jane Doe', 'confidence': 'high'}
    monkeypatch.setattr(s, 'generate_json', lambda *a, **k: ({'results': [dict(correction)]}, {}))
    named = [{'speaker': 'Member of the Public - Jann Doe'}]
    for urls in ([], ['https://made-up.example/jane'], ['https://vertexaisearch.cloud.google.com/redirect/zzz']):
        correction['source_urls'] = urls
        result, _usage = s._verify_non_roster_speakers(named, Meeting(meeting_key='m1', meeting_dir=tmp_path))
        assert named[0]['speaker'] == 'Member of the Public - Jann Doe'
        assert result['rejected_corrections'][0]['reason'] == 'source_not_retrieved'
    correction['source_urls'] = ['https://www.transit.example/staff/jane']
    s._verify_non_roster_speakers(named, Meeting(meeting_key='m1', meeting_dir=tmp_path))
    assert named[0]['speaker'] == 'Member of the Public - Jane Doe'


def test_range_overrides_rename_only_lines_inside_the_transcript_and_one_voice() -> None:
    def renamed(labels: str, start, end) -> list[int]:
        rows = [{'t0': float(i), 't1': i + 1.0, 'text': 'x', 'label': label} for i, label in enumerate(labels)]
        overrides = _extract_label_range_overrides(
            {'range_overrides': [{'start_index': start, 'end_index': end, 'name': 'Other Person'}]})
        named = join_label_mappings(rows, [{'label': label, 'speaker': 'Someone'} for label in set(labels)], overrides)
        return [i for i, row in enumerate(named) if row['speaker'] == 'Other Person']

    assert renamed('A' * 10, 2, 3) == [2, 3]
    assert renamed('ABABA', 1, 3) == [1, 2, 3]  # short mixed passage, as shown to the model
    for start, end in ((-5, 1), (8, 99_999), (0, 10), (7, 3), ('0:12:03', '0:12:09')):
        assert renamed('A' * 10, start, end) == [], (start, end)
    # Over a whole exchange, only the voice that dominates it is renamed.
    assert renamed('AAABAAACAAA', 0, 10) == [0, 1, 2, 4, 5, 6, 8, 9, 10]
    assert renamed('ABCABCABCABC', 0, 11) == []


def test_official_with_a_name_like_a_members_keeps_it(tmp_path, monkeypatch) -> None:
    from pipeline import speakers as s
    monkeypatch.setattr(s, 'current_roster', lambda _date: [{'name': 'Kevin C. Riley'}, {'name': 'Gale A. Brewer'}])
    monkeypatch.setattr(s, 'roster_csv_for_prompt', lambda _date: '')
    people = [
        ('A', 'Kevin Reilly', 'Assistant Commissioner', 'NYC Department of Transportation'),
        ('B', 'Gail Brewer', 'Council Member', ''),
    ]
    (tmp_path / 'utterances-labeled.jsonl').write_text(''.join(
        json.dumps({'t0': i, 't1': i + 1, 'text': 'Thank you.', 'label': person[0]}) + '\n' for i, person in enumerate(people)))
    monkeypatch.setattr(s, 'generate_json', lambda *a, **k: (
        {'labels': [dict(zip(('label', 'name', 'role', 'org'), person)) for person in people]}, {}))

    name_speakers_meeting(Meeting(meeting_key='m1', meeting_dir=tmp_path), write_runlog=False)

    assert [row['speaker'] for row in read_jsonl(tmp_path / 'utterances-named.jsonl')] == ['Kevin Reilly', 'Gale A. Brewer']


def test_unlabelled_speech_in_a_later_part_is_not_a_speaker() -> None:
    from pipeline.speakers import _labels_in_order
    rows = [{'t0': float(i), 't1': i + 1.0, 'text': 'x', 'label': label}
            for i, label in enumerate(['UNKNOWN', 'UNKNOWN_part2', 'speaker_1_part2'])]
    assert _labels_in_order(rows) == ['speaker_1_part2']
    named = join_label_mappings(rows, [{'label': 'UNKNOWN_part2', 'speaker': 'Julie Menin'}])
    assert [row['speaker'] for row in named] == ['UNKNOWN'] * 3


def test_failed_verification_runs_again_without_repeating_the_naming_call(tmp_path, monkeypatch) -> None:
    from pipeline import speakers as s
    monkeypatch.setenv('COUNCIL_GROUNDED_VERIFICATION', '1')
    monkeypatch.setattr(s, 'current_roster', lambda _date: [])
    monkeypatch.setattr(s, 'roster_csv_for_prompt', lambda _date: '')
    (tmp_path / 'utterances-labeled.jsonl').write_text('{"t0": 0, "t1": 1, "text": "My name is Jann Doe.", "label": "A"}\n')
    url = 'https://transit.example/staff'
    calls = []

    def generate(prompt, **_kwargs):
        if 'verifying noisy' in prompt:
            return {'results': [{'id': 'v001', 'corrected_speaker': 'Member of the Public - Jane Doe',
                                 'confidence': 'high', 'source_urls': [url]}]}, {}
        calls.append('name')
        return {'labels': [{'label': 'A', 'name': 'Jann Doe', 'role': 'public witness'}]}, {}

    def research(*_args, **_kwargs):
        calls.append('search')
        if calls.count('search') == 1:
            raise RuntimeError('search unavailable')
        return {'text': 'x', 'sources': [{'title': 'transit.example', 'uri': url}]}, {}

    monkeypatch.setattr(s, 'generate_json', generate)
    monkeypatch.setattr(s, 'generate_grounded_research', research)
    for _run in range(3):
        name_speakers_meeting(Meeting(meeting_key='m1', meeting_dir=tmp_path), write_runlog=False)
    assert calls == ['name', 'search', 'search']  # the third run finds nothing left to do
    assert read_jsonl(tmp_path / 'utterances-named.jsonl')[0]['speaker'] == 'Member of the Public - Jane Doe'
