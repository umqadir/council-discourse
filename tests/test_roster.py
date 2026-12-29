import json
import pytest
from datetime import date, datetime, timezone
from pipeline import roster


def test_dated_memberships_replace_stale_feed_without_changing_history(tmp_path, monkeypatch):
    cache = tmp_path / 'roster.csv'
    cache.write_text('name,district,party,term_start,term_end\nPrevious Member,3,Democrat,2022-01-01,2025-12-31\n')
    monkeypatch.setattr(roster, 'fetch_roster', lambda **kwargs: cache)
    monkeypatch.setattr(roster, 'fetch_memberships', lambda **kwargs: [
        {'name':'New Member','district':'3','party':'','term_start':'2026-05-13','term_end':'2029-12-31'}])
    assert roster.current_roster('2025-09-01')[0]['name'] == 'Previous Member'
    assert roster.current_roster('2026-04-01') == []
    assert roster.current_roster('2026-09-01')[0]['name'] == 'New Member'
    assert roster.current_roster('2030-01-01') == []


def test_current_roster_excludes_at_large_na_district_from_feed(tmp_path, monkeypatch):
    # The NYC Open Data feed carries the Public Advocate with district 'NA'
    # (an active citywide term). It holds no district seat and must not reach
    # the int()-keyed district roster.
    cache = tmp_path / 'roster.csv'
    cache.write_text('name,district,party,term_start,term_end\n'
                     'District Three Member,3,Democrat,2026-01-01,2029-12-31\n'
                     'Public Advocate Jumaane Williams,NA,,2026-01-01,2029-12-31\n')
    monkeypatch.setattr(roster, 'fetch_roster', lambda **kwargs: cache)
    monkeypatch.setattr(roster, 'fetch_memberships', lambda **kwargs: [])
    rows = roster.current_roster('2026-09-01')
    assert [row['name'] for row in rows] == ['District Three Member']


def test_district_number_rejects_non_district_values():
    assert roster._district_number('25') == 25
    assert roster._district_number(' 7 ') == 7
    assert roster._district_number('NA') is None
    assert roster._district_number('') is None
    assert roster._district_number(None) is None
    assert roster._district_number('0') is None
    assert roster._district_number('52') is None


def test_parser_excludes_non_district_officers_and_trims_source_names():
    record = {'OfficeRecordBodyName':'City Council','OfficeRecordExtraText':'District 03',
        'OfficeRecordFullName':'New Member ', 'OfficeRecordStartDate':'2026-05-13T00:00:00',
        'OfficeRecordEndDate':'2029-12-31T00:00:00', 'OfficeRecordId':6218}
    rows=roster._parse_memberships([record, dict(record, OfficeRecordExtraText='', OfficeRecordFullName='Public Advocate')])
    assert len(rows)==1
    assert rows[0]['name']=='New Member'
    assert rows[0]['district']=='3'
    assert rows[0]['term_start']=='2026-05-13'


def test_overlapping_terms_and_incomplete_source_fail_closed():
    row={'name':'Member','district':'3','term_start':'2026-01-01','term_end':'2029-12-31'}
    with pytest.raises(RuntimeError,match='Overlapping'):
        roster._validate_memberships([row,row],date(2026,9,21))
    with pytest.raises(RuntimeError,match='0 active'):
        roster._validate_memberships([],date(2026,9,21))


def test_fresh_membership_cache_needs_no_network_or_token(tmp_path,monkeypatch):
    cache=tmp_path/'members.json'
    cache.write_text(json.dumps({'fetched_at':datetime.now(timezone.utc).isoformat(),'rows':[{'name':'Member'}]}))
    monkeypatch.setattr(roster,'MEMBERSHIP_CACHE',cache)
    monkeypatch.delenv('LEGISTAR_TOKEN',raising=False)
    assert roster.fetch_memberships()==[{'name':'Member'}]


class _Resp:
    def __init__(self, status, text, content_type=''):
        self.status_code = status
        self.text = text
        self.headers = {'content-type': content_type}


def test_fetch_roster_retries_transient_5xx_then_succeeds(tmp_path, monkeypatch):
    cache = tmp_path / 'roster.csv'
    monkeypatch.setattr(roster, 'ROSTER_CACHE', cache)
    monkeypatch.setattr(roster.time, 'sleep', lambda *a: None)
    calls = {'n': 0}

    def fake_get(url, headers=None, timeout=None):
        calls['n'] += 1
        if calls['n'] < 3:
            return _Resp(503, 'Service unavailable')
        return _Resp(200, 'name,district,party,term_start,term_end\nX,3,,2026-01-01,2029-12-31\n')

    monkeypatch.setattr(roster.httpx, 'get', fake_get)
    assert roster.fetch_roster(force_refresh=True) == cache
    assert cache.read_text().startswith('name,district')
    assert calls['n'] == 3


def test_fetch_roster_fails_fast_on_non_transient_status(tmp_path, monkeypatch):
    cache = tmp_path / 'roster.csv'
    monkeypatch.setattr(roster, 'ROSTER_CACHE', cache)
    monkeypatch.setattr(roster.time, 'sleep', lambda *a: None)
    calls = {'n': 0}

    def fake_get(url, headers=None, timeout=None):
        calls['n'] += 1
        return _Resp(404, 'not found')

    monkeypatch.setattr(roster.httpx, 'get', fake_get)
    with pytest.raises(RuntimeError, match='404'):
        roster.fetch_roster(force_refresh=True)
    assert calls['n'] == 1  # persistent failure is not retried


def test_directory_detects_missing_successor(monkeypatch):
    class Response:
        text = '<table><tr><td>3</td><td>New Member</td><td></td><td>Manhattan</td><td>Democrat</td></tr></table>'
        def raise_for_status(self): pass
    monkeypatch.setattr(roster.httpx, 'get', lambda *a, **kw: Response())
    with pytest.raises(RuntimeError, match='district 3'):
        roster._check_directory([{'district':'3','name':'Previous Member'}])
    assert roster._check_directory([{'district':'3','name':'New M. Member'}])['3']['party']=='Democrat'


def _legistar_down(tmp_path, monkeypatch, directory_html):
    cache = tmp_path / 'members.json'
    monkeypatch.setattr(roster, 'MEMBERSHIP_CACHE', cache)
    monkeypatch.setattr(roster.time, 'sleep', lambda *a: None)
    monkeypatch.setenv('LEGISTAR_TOKEN', 'token')
    monkeypatch.setattr(roster.httpx.Client, 'get', lambda *a, **kw: _Resp(500, ''))

    class Directory:
        text = directory_html
        def raise_for_status(self): pass
    monkeypatch.setattr(roster.httpx, 'get', lambda *a, **kw: Directory())
    return cache


def _saved_roster(cache):
    rows = [{'name': f'Member {d}', 'district': str(d), 'party': '', 'term_start': '2026-01-01',
             'term_end': '2029-12-31'} for d in range(1, 52)]
    cache.write_text(json.dumps({'fetched_at': '2026-01-05T00:00:00+00:00', 'rows': rows}))
    return rows


def _directory(names):
    return '<table>' + ''.join(
        f'<tr><td>{d}</td><td>{name}</td><td></td><td></td><td>Democrat</td></tr>' for d, name in names.items()
    ) + '</table>'


def test_legistar_outage_reuses_saved_roster_confirmed_by_directory(tmp_path, monkeypatch):
    cache = _legistar_down(tmp_path, monkeypatch, _directory({d: f'Member {d}' for d in range(1, 52)}))
    rows = _saved_roster(cache)
    assert roster.fetch_memberships(force_refresh=True) == rows
    assert roster.roster_verified_at() > datetime(2026, 1, 6, tzinfo=timezone.utc)


def test_legistar_outage_keeps_old_confirmation_when_directory_differs(tmp_path, monkeypatch):
    names = {d: f'Member {d}' for d in range(1, 52)} | {7: 'Someone New'}
    cache = _legistar_down(tmp_path, monkeypatch, _directory(names))
    rows = _saved_roster(cache)
    assert roster.fetch_memberships(force_refresh=True) == rows
    assert roster.roster_verified_at() == datetime(2026, 1, 5, tzinfo=timezone.utc)


def test_edge_block_page_counts_as_a_legistar_outage(tmp_path, monkeypatch):
    cache = _legistar_down(tmp_path, monkeypatch, _directory({d: f'Member {d}' for d in range(1, 52)}))
    monkeypatch.setattr(roster.httpx.Client, 'get',
                        lambda *a, **kw: _Resp(403, '<H1>Access Denied</H1>', 'text/html'))
    rows = _saved_roster(cache)
    assert roster.fetch_memberships(force_refresh=True) == rows


def test_api_refusing_the_token_is_not_an_outage(tmp_path, monkeypatch):
    cache = _legistar_down(tmp_path, monkeypatch, '')
    monkeypatch.setattr(roster.httpx.Client, 'get', lambda *a, **kw: _Resp(403, ''))
    _saved_roster(cache)
    with pytest.raises(RuntimeError, match='HTTP 403') as raised:
        roster.fetch_memberships(force_refresh=True)
    assert not isinstance(raised.value, roster.RosterSourceUnavailable)


def test_legistar_outage_without_saved_roster_fails(tmp_path, monkeypatch):
    _legistar_down(tmp_path, monkeypatch, '')
    with pytest.raises(roster.RosterSourceUnavailable, match='HTTP 500'):
        roster.fetch_memberships(force_refresh=True)


def test_office_records_fetch_identifies_itself_to_avoid_403(monkeypatch):
    # webapi.legistar.com 403s the default httpx client name; the client must
    # send a descriptive User-Agent or the whole discover stage fails.
    seen = {}

    class EmptyResp:
        status_code = 200
        headers = {}
        def json(self):
            return []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            seen['headers'] = kwargs.get('headers') or {}
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False
        def get(self, *args, **kwargs):
            return EmptyResp()

    monkeypatch.setattr(roster.httpx, 'Client', FakeClient)
    assert roster._fetch_office_records('token') == []
    assert seen['headers'].get('User-Agent') == roster.HTTP_USER_AGENT
