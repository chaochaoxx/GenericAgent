"""L4 Session Log Processor — compress & extract history.
Format A (JSON): kept as-is.  Format B (Raw): strip sys prompt & assistant echo.
"""
import re, os, json, ast
from datetime import datetime

L4_DIR = os.path.dirname(os.path.abspath(__file__))

_RE_PROMPT   = re.compile(r'^=== Prompt ===(?: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}))?', re.M)
_RE_RESPONSE = re.compile(r'^=== Response ===(?: (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}))?', re.M)
_RE_USER     = re.compile(r'^=== USER ===$', re.M)
_RE_ASST     = re.compile(r'^=== ASSISTANT ===$', re.M)
_RE_ANY_MARKER = re.compile(r'^=== (?:Prompt|Response|USER|ASSISTANT) ===(?:.*)?$', re.M)

def _ts_fmt(ts_str):
    """'2026-04-03 20:13:06' → '0403_2013'"""
    try: return datetime.strptime(ts_str.strip(), '%Y-%m-%d %H:%M:%S').strftime('%m%d_%H%M')
    except Exception: return None

def _detect_format(text):
    """Detect A (json) vs B (raw) by checking content after first Prompt marker."""
    m = _RE_PROMPT.search(text)
    if not m: return 'unknown'
    return 'json' if re.match(r'\s*\{', text[m.end():m.end()+200]) else 'raw'

def _parse_sections(text):
    """Split text into (type, marker_line, body) tuples."""
    markers = list(_RE_ANY_MARKER.finditer(text))
    if not markers:
        return [('preamble', '', text)]
    _MAP = {'Prompt': 'prompt', 'Response': 'response', 'USER': 'user', 'ASSISTANT': 'assistant'}
    sections = []
    if markers[0].start() > 0:
        sections.append(('preamble', '', text[:markers[0].start()]))
    for i, m in enumerate(markers):
        line = m.group()
        end = markers[i+1].start() if i+1 < len(markers) else len(text)
        typ = next((v for k, v in _MAP.items() if line.startswith(f'=== {k}')), None)
        if typ:
            sections.append((typ, line, text[m.end():end]))
    return sections

def _compress_session_to_memory(src):
    """Pure in-memory compression (no temp files): returns (base_sn, payload_bytes, compressed_text, info) or (None, None, None, reason)."""
    with open(src, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    timestamps = [m.group(1) for m in _RE_PROMPT.finditer(text) if m.group(1)]
    if not timestamps:  # fallback to Response timestamps
        timestamps = [m.group(1) for m in _RE_RESPONSE.finditer(text) if m.group(1)]
    if not timestamps:
        return None, None, None, 'no timestamps found'
    ts_first, ts_last = _ts_fmt(timestamps[0]), _ts_fmt(timestamps[-1])
    if not ts_first:
        return None, None, None, 'bad timestamp format'
    base_sn = f"{ts_first}-{ts_last or ts_first}"
    fmt = _detect_format(text)
    compressed = _compress_raw(text) if fmt == 'raw' else text
    payload = compressed.encode('utf-8')
    if len(payload) < 4500:
        return None, None, None, f'too small after compress ({len(compressed)}B)'
    orig_kb, new_kb = os.path.getsize(src) // 1024, len(payload) // 1024
    ratio = (1 - new_kb / max(orig_kb, 1)) * 100
    info = {'src': os.path.basename(src), 'dst': f"{base_sn}.txt", 'fmt': fmt,
            'orig_kb': orig_kb, 'new_kb': new_kb, 'ratio': f'{ratio:.0f}%',
            'year': timestamps[0][:4]}
    return base_sn, payload, compressed, info


def compress_session(src, dst_dir=None):
    """Compress model_responses_xxx.txt → MMDD_HHMM-MMDD_HHMM.txt. Returns (dst, stats) or (None, reason)."""
    dst_dir = dst_dir or L4_DIR
    base_sn, payload, compressed, info = _compress_session_to_memory(src)
    if base_sn is None:
        return None, info
    name = f"{base_sn}.txt"
    dst = os.path.join(dst_dir, name)
    stem, suffix = base_sn, 1
    while os.path.exists(dst):
        suffix += 1
        name = f'{stem}_{suffix}.txt'
        dst = os.path.join(dst_dir, name)
    with open(dst, 'w', encoding='utf-8', newline='') as f:
        f.write(compressed)
    info['dst'] = name
    info['new_kb'] = os.path.getsize(dst) // 1024
    return dst, info

def _compress_raw(text):
    """Format B: strip system prompt (Prompt→USER) and assistant echo (ASSISTANT→Response)."""
    sections = _parse_sections(text)
    out = []
    for i, (typ, line, body) in enumerate(sections):
        if typ == 'prompt':
            out.append(line + '\n')
            if not (i+1 < len(sections) and sections[i+1][0] == 'user'):
                out.append(body)  # no USER follows → keep body
        elif typ in ('user', 'response'):
            out.append(line + '\n')
            out.append(body)
        elif typ == 'preamble':
            out.append(body)
        # assistant → skip (redundant echo)
    return ''.join(out)

_RE_HISTORY = re.compile(r'<history>(.*?)</history>', re.S)

def _parse_history_block(raw):
    """Parse <history> block into ['[USER]...', '[Agent]...'] lines."""
    lines = [l.strip(' \t\r') for l in raw.split('\n') if l.strip(' \t\r')]
    parsed = [l for l in lines if l.startswith('[USER]') or l.startswith('[Agent]')]
    if len(parsed) >= 2:
        return parsed
    # JSON format: literal \\n separators
    joined = raw.strip(' \t\r\n')
    if '\\n[USER]' in joined or '\\n[Agent]' in joined:
        parts = joined.replace('\\n', '\n').split('\n')
        parsed = [p.strip(' \t\r') for p in parts if p.strip(' \t\r') and (p.strip(' \t\r').startswith('[USER]') or p.strip(' \t\r').startswith('[Agent]'))]
        if parsed: return parsed
    return parsed or []

def _merge_history_blocks(all_blocks):
    """Merge sliding-window history blocks into one deduplicated list."""
    if not all_blocks: return []
    acc = list(all_blocks[0])
    for block in all_blocks[1:]:
        if not block: continue
        if not acc:
            acc = list(block); continue
        best = 0
        for k in range(1, min(len(acc), len(block)) + 1):
            if acc[-k:] == block[:k]: best = k
        if best > 0:
            acc.extend(block[best:])
        elif block[0] in acc:
            idx = len(acc) - 1 - acc[::-1].index(block[0])
            match_len = 0
            for j in range(min(len(block), len(acc) - idx)):
                if acc[idx + j] == block[j]: match_len = j + 1
                else: break
            acc.extend(block[match_len:])
        else:
            acc.extend(block)
    return acc

def _extract_history_from_text(text):
    all_blocks = [parsed for m in _RE_HISTORY.finditer(text)
                  if (parsed := _parse_history_block(m.group(1)))]
    if all_blocks:
        return list(dict.fromkeys(_merge_history_blocks(all_blocks)))
    return []


def extract_history(src, session_name=None):
    """Extract [USER]/[Agent] history from session file."""
    with open(src, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    return _extract_history_from_text(text)

def format_history_block(session_name, history_lines):
    """Format history lines into all_histories.txt block format."""
    sep = '=' * 60
    return f"{sep}\nSESSION: {session_name}\n{sep}\n" + '\n'.join(history_lines) + '\n'

import tempfile, shutil, zipfile, glob, time, zlib, sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

_SEP = '=' * 60


@dataclass
class _Candidate:
    session_name: str
    index_key: str
    payload: bytes
    history: list
    raw_path: str
    month_key: str
    status: str  # 'new' | 'same_zip' | 'same_batch'
    fingerprint: tuple


def _is_block_header(lines, idx):
    return (
        idx + 2 < len(lines)
        and lines[idx] == _SEP
        and lines[idx + 1].startswith('SESSION: ')
        and lines[idx + 2] == _SEP
    )


def _read_history_index(l4_dir):
    """Parse all_histories.txt strictly using physical newlines (\\r\\n / \\n, NOT Unicode line separators),
    distinguishing a recoverable trailing header-only block at EOF from structural corruption or duplicate keys.
    Returns (blocks_dict, clean_prefix_text). Raises ValueError on corruption."""
    hist_path = os.path.join(l4_dir, 'all_histories.txt')
    try:
        with open(hist_path, 'r', encoding='utf-8', newline='') as f:
            raw_text = f.read()
    except FileNotFoundError:
        return {}, ''
    # Read raw lines split strictly on physical newlines (\n / \r\n), preserving Unicode line separators (U+2028/U+2029)
    raw_lines = re.findall(r'[^\n]*\n|[^\n]+', raw_text)
    lines = [l.rstrip('\r\n') for l in raw_lines]
    n = len(lines)
    i = 0
    while i < n and not lines[i].strip(' \t'):
        i += 1
    if i == n:
        return {}, ''
    if not _is_block_header(lines, i):
        raise ValueError(f"corrupt history index ({hist_path}): unexpected content before first SESSION header")
    blocks, valid_end = {}, n
    while i < n:
        key = lines[i + 1][len('SESSION: '):].strip(' \t')
        if not key:
            raise ValueError(f"corrupt history index ({hist_path}): empty SESSION key at line {i + 2}")
        if key in blocks:
            raise ValueError(f"corrupt history index ({hist_path}): duplicate SESSION {key}")
        j = i + 3
        body = []
        while j < n and not _is_block_header(lines, j):
            s = lines[j].strip(' \t')
            if s:
                if not (s.startswith('[USER]') or s.startswith('[Agent]')):
                    raise ValueError(f"corrupt history index ({hist_path}): invalid history line at line {j + 1}")
                body.append(s)
            j += 1
        if not body:
            if j == n:
                valid_end = i  # recoverable truncated trailing header at EOF
                break
            raise ValueError(f"corrupt history index ({hist_path}): empty block for SESSION {key}")
        blocks[key] = body
        i = j
    return blocks, ''.join(raw_lines[:valid_end])


def _parse_indexed_sessions(l4_dir):
    """Return {session_key: [lines]} for complete history blocks in all_histories.txt."""
    blocks, _ = _read_history_index(l4_dir)
    return blocks


def _existing_sessions(l4_dir):
    """Read complete session keys already in all_histories.txt."""
    return set(_parse_indexed_sessions(l4_dir))


_RE_YEAR_ZIP = re.compile(r'([0-9]{4})-([0-9]{2})\.zip')


def _resolve_bare_key_owner_year(l4_dir, sn, existing_index, zip_cache):
    """Determine which year owns legacy bare key `sn` strictly by matching its indexed history against ASCII YYYY-MM.zip members.
    Never guesses ownership when zero ZIP members match bare_hist; decodes ZIP member bytes as strict UTF-8.
    Returns (owner_year_or_None, ambiguous_bool)."""
    bare_hist = existing_index.get(sn)
    if bare_hist is None:
        return None, False
    month = sn[:2]
    arcname = f"{sn}.txt"
    try:
        entries = sorted(os.listdir(l4_dir))
    except FileNotFoundError:
        return None, False
    matching_years = []
    present_years = []
    for entry in entries:
        m = _RE_YEAR_ZIP.fullmatch(entry)
        if not m or m.group(2) != month:
            continue
        yr = m.group(1)
        mk = f"{yr}-{month}"
        if mk not in zip_cache:
            zip_cache[mk] = _load_zip_members(os.path.join(l4_dir, entry))
        payload = zip_cache[mk].get(arcname)
        if payload is None:
            continue
        present_years.append(yr)
        member_hist = _extract_history_from_text(payload.decode('utf-8'))
        if member_hist == bare_hist:
            matching_years.append(yr)
    if len(matching_years) == 1:
        return matching_years[0], False
    if len(matching_years) > 1:
        # Narrow out years that already have an explicit year-scoped key
        unowned = [yr for yr in matching_years if f"{yr}-{sn}" not in existing_index]
        if len(unowned) == 1:
            return unowned[0], False
        return None, True
    # Zero ZIP members matched bare_hist: if any YYYY-MM.zip has sn.txt, ownership is unprovable/ambiguous
    return None, bool(present_years)


def _find_existing_index_key(l4_dir, year, sn, hist, existing_index, status, zip_cache):
    """Use YYYY-MMDD_HHMM for cross-year uniqueness; validate bare-key ownership BEFORE reusing explicit year_key
    so an ambiguous legacy bare key is never silently bypassed.
    Returns (index_key, error_or_None)."""
    year_key = f"{year}-{sn}"
    if sn in existing_index:
        owner_year, ambiguous = _resolve_bare_key_owner_year(l4_dir, sn, existing_index, zip_cache)
        if ambiguous:
            return year_key, f"ambiguous legacy bare index key:{sn}"
        if year_key in existing_index:
            if owner_year == year:
                return year_key, f"duplicate legacy bare and year-scoped index keys:{sn}"
            return year_key, None
        if owner_year == year:
            return sn, None
        if owner_year is not None:
            return year_key, None  # bare key uniquely belongs to another year
        if status == 'same_zip' or (hist and existing_index[sn] == hist):
            return sn, None
    return year_key, None


def _raw_lock_path(raw_path):
    base = os.path.splitext(os.path.basename(raw_path))[0]
    return os.path.join(os.path.dirname(os.path.abspath(raw_path)), '.locks', base + '.lock')


def _is_raw_locked(raw_path):
    """Check whether a TUI /continue lockfile exists; only FileNotFoundError means unlocked.
    Non-FileNotFoundError OSErrors propagate so callers record an error rather than masking as recent/locked."""
    lf = _raw_lock_path(raw_path)
    try:
        os.stat(lf)
        return True  # any existing lockfile (fresh or stale) blocks archival; never unlink foreign locks
    except FileNotFoundError:
        return False


@contextmanager
def _os_file_lock(lock_path):
    """Kernel-enforced exclusive file lock (POSIX flock / Windows msvcrt)."""
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    if fcntl is not None:
        with open(lock_path, 'a+b') as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return
    if msvcrt is not None:
        with open(lock_path, 'a+b') as fh:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            try: yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return
    raise RuntimeError("No OS-level file locking backend (fcntl/msvcrt) available for L4 archiver")


@contextmanager
def _archiver_lock(l4_dir):
    """Serialize concurrent batch_process runs via OS-level exclusive file lock."""
    with _os_file_lock(os.path.join(l4_dir, '.compress_session.lock')):
        yield


def _stat_fingerprint(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _raw_fingerprint(path):
    return _stat_fingerprint(os.stat(path))


def _load_zip_members(zpath):
    """Read and verify all existing members of a monthly zip; only FileNotFoundError means empty."""
    members = {}
    try:
        zf = zipfile.ZipFile(zpath, 'r')
    except FileNotFoundError:
        return {}
    with zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"corrupt member {bad} in {zpath}")
        for info in zf.infolist():
            if info.filename in members:
                raise zipfile.BadZipFile(f"duplicate member {info.filename} in {zpath}")
            members[info.filename] = zf.read(info.filename)
    return members


def _is_slot_of(arcname, base_sn):
    return arcname == f"{base_sn}.txt" or (arcname.startswith(f"{base_sn}_") and arcname.endswith('.txt'))


def _resolve_session_slot(base_sn, payload, zip_members, batch_members):
    """Resolve stable archive member name against existing zip and current batch.
    Returns (session_name, status) where status is 'same_zip', 'same_batch', 'new', or 'conflict'."""
    for name, data in zip_members.items():
        if _is_slot_of(name, base_sn) and data == payload:
            return name[:-4], 'same_zip'
    for name, data in batch_members.items():
        if _is_slot_of(name, base_sn) and data == payload:
            return name[:-4], 'same_batch'
    if f"{base_sn}.txt" in zip_members:
        return base_sn, 'conflict'
    suffix = 1
    while True:
        sn = base_sn if suffix == 1 else f"{base_sn}_{suffix}"
        arcname = f"{sn}.txt"
        if arcname not in zip_members and arcname not in batch_members:
            return sn, 'new'
        suffix += 1


def _atomic_write_replace(target_path, prefix, write_and_verify):
    """Shared atomic commit helper: write + verify temp file in target directory, then os.replace."""
    parent = os.path.dirname(os.path.abspath(target_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix='.tmp', dir=parent)
    os.close(fd)
    replaced = False
    try:
        write_and_verify(tmp_path)
        os.replace(tmp_path, target_path)
        replaced = True
    finally:
        if not replaced:
            try: os.remove(tmp_path)
            except OSError: pass


def _write_zip_atomic(zpath, existing_members, new_items):
    """Write existing + new members to a temp zip, fsync, verify every member byte-for-byte, then os.replace."""
    expected = dict(existing_members)
    for arcname, payload in new_items:
        expected[arcname] = payload

    def _build_and_verify(tmp_zip):
        with zipfile.ZipFile(tmp_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
            for arcname, data in expected.items():
                zf.writestr(arcname, data)
        with open(tmp_zip, 'r+b') as fh:
            fh.flush()
            os.fsync(fh.fileno())
        with zipfile.ZipFile(tmp_zip, 'r') as verify_zf:
            bad = verify_zf.testzip()
            if bad is not None:
                raise zipfile.BadZipFile(f"corrupt member {bad} in {tmp_zip}")
            if set(verify_zf.namelist()) != set(expected) or len(verify_zf.namelist()) != len(expected):
                raise zipfile.BadZipFile(f"member set mismatch in {tmp_zip}")
            for arcname, data in expected.items():
                if verify_zf.read(arcname) != data:
                    raise OSError(f"archive verification mismatch for {arcname}")

    _atomic_write_replace(zpath, '.cs_zip_', _build_and_verify)


def _write_history_index_atomic(l4_dir, additions):
    """Atomically append new complete history blocks to all_histories.txt with fsync and byte-for-byte readback check."""
    if not additions: return
    hist_path = os.path.join(l4_dir, 'all_histories.txt')
    _, clean_text = _read_history_index(l4_dir)
    chunks = [clean_text] if clean_text else []
    for key, hist in additions:
        sep = '' if not chunks else ('\n' if chunks[-1].endswith('\n') else '\n\n')
        chunks.append(sep + format_history_block(key, hist))
    expected_bytes = ''.join(chunks).encode('utf-8')

    def _build_and_verify(tmp_hist):
        with open(tmp_hist, 'wb') as f:
            f.write(expected_bytes)
            f.flush()
            os.fsync(f.fileno())
        with open(tmp_hist, 'rb') as verify_f:
            actual_bytes = verify_f.read()
        if actual_bytes != expected_bytes:
            raise OSError(f"history index verification mismatch ({len(actual_bytes)}B != {len(expected_bytes)}B)")

    _atomic_write_replace(hist_path, '.cs_hist_', _build_and_verify)


def _safe_mtime(path):
    try: return os.path.getmtime(path)
    except FileNotFoundError: return None


def _list_raw_candidates(src):
    """List candidate raw session logs, failing loud on source-directory OSErrors other than FileNotFoundError."""
    if isinstance(src, (list, tuple)):
        return sorted(src)
    try:
        entries = os.listdir(src)
    except FileNotFoundError:
        return []
    return sorted(
        os.path.join(src, name) for name in entries
        if name.startswith('model_responses_') and name.endswith('.txt')
    )


def batch_process(src, l4_dir=None, dry_run=True, delete_raw=False):
    """Batch compress + extract history + archive.
    dry_run=True (default) performs strictly zero filesystem writes.
    delete_raw=False (default) keeps raw logs intact after verified archival so concurrent TUI/CLI
    writers cannot race with unlink; pass delete_raw=True (--delete-raw) only when raw logs are quiesced."""
    l4_dir = os.path.normpath(l4_dir or L4_DIR)
    lock_ctx = nullcontext() if dry_run else _archiver_lock(l4_dir)
    with lock_ctx:
        all_candidates = _list_raw_candidates(src)
        dated = [(mt, fp) for fp in all_candidates if (mt := _safe_mtime(fp)) is not None]
        raw_files = [fp for _, fp in sorted(dated, key=lambda x: x[0])][:-10]  # always retain 10 newest raw files
        if not raw_files:
            print("No raw files found"); return {'processed': 0, 'skipped': 0, 'errors': 0, 'new_sessions': 0, 'deleted_raw': 0}

        existing_index = _parse_indexed_sessions(l4_dir)
        print(f"Found {len(raw_files)} raw, {len(existing_index)} existing in L4")

        cutoff = time.time() - 7200  # skip files modified within 2h
        results, skipped, errors = [], [], []
        zip_cache, batch_members = {}, defaultdict(dict)

        def _p1_err(fname, msg):
            print(f"  [P1 ERR] {fname}: {msg}")
            errors.append((fname, msg))

        # Phase 1: In-memory compress + extract (strictly zero temp/L4 disk writes; single stat for cutoff & fingerprint)
        for fp in raw_files:
            fname = os.path.basename(fp)
            try:
                st_before = os.stat(fp)
            except FileNotFoundError:
                skipped.append((fname, 'missing')); continue
            except OSError as e:
                _p1_err(fname, str(e)); continue
            if st_before.st_mtime > cutoff:
                skipped.append((fname, 'recent')); continue
            fp_before = _stat_fingerprint(st_before)
            try:
                if _is_raw_locked(fp):
                    skipped.append((fname, 'locked')); continue
                base_sn, payload, compressed, info = _compress_session_to_memory(fp)
                if base_sn is None:
                    skipped.append((fname, info)); continue
                if _raw_fingerprint(fp) != fp_before:
                    skipped.append((fname, 'modified_during_read')); continue
                hist = _extract_history_from_text(compressed)
                year = info.get('year', '2026') if isinstance(info, dict) else '2026'
                mk = f"{year}-{base_sn[:2]}"
                if mk not in zip_cache:
                    zip_cache[mk] = _load_zip_members(os.path.join(l4_dir, f"{mk}.zip"))
                sn, status = _resolve_session_slot(base_sn, payload, zip_cache[mk], batch_members[mk])
                index_key, key_err = _find_existing_index_key(l4_dir, year, sn, hist, existing_index, status, zip_cache)
                if key_err:
                    _p1_err(fname, key_err); continue
                if status == 'conflict':
                    _p1_err(fname, f"archive conflict:{mk}.zip/{sn}.txt"); continue
                if status == 'new' and index_key in existing_index:
                    _p1_err(fname, f"index exists without zip:{mk}.zip/{sn}.txt"); continue
                if status == 'same_zip' and index_key in existing_index and existing_index[index_key] != hist:
                    _p1_err(fname, f"index conflict:{index_key}"); continue
                if status == 'same_zip' and (not hist or existing_index.get(index_key) == hist):
                    # Already archived and indexed identically; intentionally retain raw file on duplicate retry
                    # rather than unlinking without a fresh archive write.
                    skipped.append((fname, f'dup:{index_key}')); continue
                if status == 'new':
                    batch_members[mk][f"{sn}.txt"] = payload
                results.append(_Candidate(sn, index_key, payload, hist, fp, mk, status, fp_before))
            except (OSError, zipfile.BadZipFile, zlib.error, UnicodeError) as e:
                _p1_err(fname, str(e))
        results.sort(key=lambda c: c.index_key)

        new_archive_count = sum(1 for c in results if c.status == 'new')
        print(f"\nP1: {len(results)} candidates ({new_archive_count} new), {len(skipped)} skip, {len(errors)} err")
        for f, r in skipped[:5]: print(f"  SKIP {f}: {r}")
        if results: print(f"  Range: {results[0].index_key} → {results[-1].index_key}")

        if dry_run:
            print("\n[DRY RUN] Pass dry_run=False to execute.")
            return {'processed': len(results), 'skipped': len(skipped),
                    'errors': len(errors), 'new_sessions': new_archive_count,
                    'sessions': [c.session_name for c in results]}

        # Phase 2: Atomically archive monthly zips before touching index or deleting raw files
        by_month = defaultdict(list)
        for cand in results:
            by_month[cand.month_key].append(cand)
        archived = []
        for mk, items in sorted(by_month.items()):
            zpath = os.path.join(l4_dir, f"{mk}.zip")
            new_entries, seen_arc = [], set()
            for cand in items:
                arcname = f"{cand.session_name}.txt"
                if cand.status == 'new' and arcname not in seen_arc:
                    new_entries.append((arcname, cand.payload))
                    seen_arc.add(arcname)
            try:
                if new_entries:
                    _write_zip_atomic(zpath, zip_cache[mk], new_entries)
                    for arcname, payload in new_entries:
                        zip_cache[mk][arcname] = payload
            except (OSError, zipfile.BadZipFile, zlib.error) as e:
                for cand in items:
                    err = f"zip write failed ({zpath}): {e}"
                    print(f"  [P2 ERR] {os.path.basename(cand.raw_path)}: {err}")
                    errors.append((os.path.basename(cand.raw_path), err))
                continue
            archived.extend(items)
            print(f"  {mk}.zip: +{len(new_entries)}")

        # Phase 3: Atomically update all_histories.txt for archived sessions with extractable history
        additions, seen_hist = [], set()
        for cand in archived:
            if cand.history and existing_index.get(cand.index_key) != cand.history and cand.index_key not in seen_hist:
                additions.append((cand.index_key, cand.history))
                seen_hist.add(cand.index_key)
        indexed = []
        try:
            _write_history_index_atomic(l4_dir, additions)
            for key, hist in additions:
                existing_index[key] = hist
            indexed = list(archived)
            if additions:
                print(f"Appended {len(additions)} sessions to all_histories.txt")
        except (OSError, ValueError, UnicodeError) as e:
            for cand in archived:
                err = f"history index write failed: {e}"
                print(f"  [P3 ERR] {os.path.basename(cand.raw_path)}: {err}")
                errors.append((os.path.basename(cand.raw_path), err))

        # Phase 4: Optional raw-file deletion (opt-in via delete_raw=True / --delete-raw; ONLY for quiesced logs).
        # Best-effort guard skips files with a TUI lockfile or changed stat fingerprint since Phase 1.
        deleted = 0
        if delete_raw:
            for cand in indexed:
                fname = os.path.basename(cand.raw_path)
                try:
                    if _is_raw_locked(cand.raw_path) or _raw_fingerprint(cand.raw_path) != cand.fingerprint:
                        err = "raw file modified or locked during archival"
                        print(f"  [P4 SKIP] {fname}: {err}")
                        errors.append((fname, err))
                        continue
                    os.remove(cand.raw_path)
                    deleted += 1
                except OSError as e:
                    err = f"delete failed: {e}"
                    print(f"  [P4 ERR] {fname}: {err}")
                    errors.append((fname, err))
            print(f"Deleted {deleted}/{len(indexed)} raw files")
        else:
            print(f"Retained {len(indexed)} archived raw files (pass --delete-raw to unlink quiesced logs)")

        report = {'processed': len(indexed), 'skipped': len(skipped),
                  'errors': len(errors), 'new_sessions': sum(1 for c in indexed if c.status == 'new'),
                  'deleted_raw': deleted}
        print(f"\nDone: {report}")
        return report

# ── CLI ──
RAW_DIR = os.path.join(os.path.dirname(os.path.dirname(L4_DIR)), 'temp', 'model_responses')

def _cli_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='L4 session archiver')
    ap.add_argument('src', nargs='?', default=RAW_DIR, help='raw files dir')
    ap.add_argument('--run', action='store_true', help='actually execute (default: dry run)')
    ap.add_argument('--delete-raw', action='store_true', help='unlink freshly archived raw logs after verified archival (quiesced logs only; already-archived duplicates are retained)')
    args = ap.parse_args(argv)
    try:
        report = batch_process(args.src, dry_run=not args.run, delete_raw=args.delete_raw)
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile, zlib.error, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 1 if report.get('errors', 0) > 0 else 0

if __name__ == '__main__':
    sys.exit(_cli_main())