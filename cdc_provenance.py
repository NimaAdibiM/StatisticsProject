"""Offline verification of CDC provenance evidence archived by the Work run.

This cross-checks independently recorded HTTP download evidence, metadata, and
local bytes. It does not make a live HTTP request or assert a CDC-signed digest.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_checks(root: Path, names: list[str]) -> list[tuple[str, bool, str, str]]:
    """Return per-file (control, passed, observed, expected) provenance checks.

    Caller should treat all failures as fatal before deriving or writing data.
    """
    root = Path(root)
    directory = root / 'reports/phase1/source_checks'
    archives = sorted(directory.glob('*.json'))
    if not archives:
        return [('CDC_recorded_http_evidence_present', False, 'no archived HTTP verification report',
                 'at least one successful, recorded check of all five direct CDC XPT URLs')]

    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))

    try:
        archived = read(root / 'docs/cdc/official_download_verification.json')
        manifest = read(root / 'docs/cdc/snapshot_manifest.json')
                                                                             
                                                                          
                                                                         
        recorded = None
        for path in reversed(archives):
            candidate = read(path)
            if (isinstance(candidate, list) and len(candidate) == len(names) and
                {x.get('file') for x in candidate} == set(names) and
                all(x.get('status') == 'PASS' for x in candidate)):
                recorded = candidate
                break
        if recorded is None:
            raise ValueError('No complete successful archived CDC HTTP verification')
        if not isinstance(archived, list):
            raise ValueError('Initial HTTP verification must be a list of records')
        if (len(archived) != len(names) or len(recorded) != len(names) or
            set(x['file'] for x in archived) != set(names) or
            set(x['file'] for x in recorded) != set(names) or
            len(manifest) != len(names) or set(manifest) != set(names)):
            raise ValueError('Missing, duplicate, or unexpected CDC evidence files')
        indexed = {r['file']: r for r in archived}
        checks = {r['file']: r for r in recorded}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return [('CDC_evidence_parse_and_completeness', False, str(exc),
                 'well-formed, unique, complete official and recorded downloads and codebook manifests')]

    results = []
    for name in names:
        official = indexed[name]
        recorded_check = checks[name]
        codebook_info = manifest[name]
        raw = root / 'data/raw' / f'{name}.xpt'
        book = root / 'docs/cdc' / f'{name}.htm'
        xpt_url = f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.xpt'
        codebook_url = f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{name}.htm'
        if not raw.is_file() or not book.is_file():
            results.append((name+'_CDC_source_files', False, 'missing raw XPT or codebook snapshot',
                            'both raw XPT and CDC codebook snapshot present'))
            continue
        local_hash = sha256(raw)
        local_bytes = raw.stat().st_size
        record_values_match = all([
            official.get('url') == xpt_url,
            official.get('http_bytes') == local_bytes,
            official.get('official_sha256') == local_hash,
            official.get('local_sha256') == local_hash,
            official.get('header_ok') is True,
            recorded_check.get('url') == xpt_url,
            recorded_check.get('final_url') == xpt_url,
            recorded_check.get('http_status') == 200,
            recorded_check.get('status') == 'PASS',
            recorded_check.get('bytes') == local_bytes,
            recorded_check.get('official_sha256') == local_hash,
            recorded_check.get('local_sha256') == local_hash,
            recorded_check.get('header_ok') is True,
        ])
        results.append((name+'_CDC_archived_HTTP_evidence', record_values_match,
                        f'bytes={local_bytes}; sha256={local_hash}; archived_URL={official.get("url")}; '
                        f'HTTP={recorded_check.get("http_status")}; recorded_status={recorded_check.get("status")}',
                        f'URL={xpt_url}; matching bytes and digest in BOTH archived HTTP records; HTTP 200'))
        try:
            timestamps_valid = all(datetime.fromisoformat(stamp).tzinfo is not None
                                   for stamp in (official['accessed_utc'], recorded_check['utc'],
                                                 codebook_info['accessed_utc']))
        except (ValueError, TypeError, KeyError):
            timestamps_valid = False
        results.append((name+'_CDC_evidence_timestamps', timestamps_valid,
                        f'initial={official.get("accessed_utc")}; recheck={recorded_check.get("utc")}',
                        'parseable, timezone-aware timestamps for archived downloads and codebook'))
        html = book.read_text(encoding='utf-8', errors='replace')
        book_valid = all([
            codebook_info.get('url') == codebook_url,
            codebook_info.get('sha256') == sha256(book),
            'August 2021-August 2023 Data Documentation' in html,
            f'{name}.xpt' in html,
            'First Published:' in html,
        ])
        results.append((name+'_CDC_codebook_document_identity', book_valid,
                        f'URL={codebook_info.get("url")}; file={name}.xpt; snapshot_sha256={sha256(book)}',
                        f'URL={codebook_url}; same-cycle CDC codebook identity and archived digest'))
    return results
