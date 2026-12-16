import json
import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
L4_DIR = ROOT / "memory" / "L4_raw_sessions"
for p in (str(ROOT), str(L4_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import compress_session as cs


def _make_raw_session(
    ts_start="2026-04-03 20:13:06",
    ts_end="2026-04-03 20:25:10",
    tag="alpha",
    size=5000,
    with_history=True,
    hist_tag=None,
):
    pad = (f"detail-{tag}-" * ((size // 12) + 20))[:size]
    ht = tag if hist_tag is None else hist_tag
    hist = f"<history>\n[USER] task {ht}\n[Agent] step {ht}\n</history>\n" if with_history else ""
    return (
        f"=== Prompt === {ts_start}\n"
        f"system prompt header\n"
        f"=== USER ===\n"
        f"{hist}"
        f"{pad}\n"
        f"=== ASSISTANT ===\n"
        f"echo assistant\n"
        f"=== Response === {ts_start}\n"
        f"mid {tag}\n"
        f"=== Prompt === {ts_end}\n"
        f"system prompt header\n"
        f"=== USER ===\n"
        f"follow up {tag}\n"
        f"=== Response === {ts_end}\n"
        f"done {tag}\n"
    )


def _write_with_mtime(path, content, age_seconds):
    path.write_text(content, encoding="utf-8")
    ts = time.time() - age_seconds
    os.utime(path, (ts, ts))


def _seed_keepers(raw_dir, count=10, base_age=100):
    keepers = []
    for idx in range(count):
        p = raw_dir / f"model_responses_keep_{idx:02d}.txt"
        _write_with_mtime(
            p,
            _make_raw_session(
                ts_start=f"2026-04-09 10:{idx:02d}:00",
                ts_end=f"2026-04-09 10:{idx:02d}:30",
                tag=f"k{idx}",
            ),
            age_seconds=base_age + idx,
        )
        keepers.append(p)
    return keepers


class TestBatchProcessArchivalSafety(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.raw_dir = self.base / "raw"
        self.l4_dir = self.base / "l4"
        self.raw_dir.mkdir()
        self.l4_dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def test_default_run_retains_raw_and_is_idempotent_on_rerun(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="retain_default"), age_seconds=20000)

        rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False)
        self.assertEqual(rep1["processed"], 1)
        self.assertEqual(rep1["new_sessions"], 1)
        self.assertEqual(rep1["deleted_raw"], 0)
        self.assertEqual(rep1["errors"], 0)
        self.assertTrue(target.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertEqual(zf.namelist(), ["0403_2013-0403_2025.txt"])
        self.assertIn("SESSION: 2026-0403_2013-0403_2025", (self.l4_dir / "all_histories.txt").read_text(encoding="utf-8"))

        # Re-running with default delete_raw=False skips the already archived duplicate cleanly
        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False)
        self.assertEqual(rep2["processed"], 0)
        self.assertEqual(rep2["skipped"], 1)
        self.assertEqual(rep2["errors"], 0)
        self.assertEqual(rep2["deleted_raw"], 0)
        self.assertTrue(target.exists())

    def test_zip_open_failure_preserves_raw_and_succeeds_on_retry(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="retry1"), age_seconds=20000)

        with mock.patch.object(cs, "_write_zip_atomic", side_effect=OSError("disk full")):
            report1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)

        self.assertEqual(report1["processed"], 0)
        self.assertEqual(report1["deleted_raw"], 0)
        self.assertEqual(report1["errors"], 1)
        self.assertTrue(target.exists())
        self.assertFalse((self.l4_dir / "all_histories.txt").exists())

        report2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(report2["processed"], 1)
        self.assertEqual(report2["deleted_raw"], 1)
        self.assertFalse(target.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertIn("0403_2013-0403_2025.txt", zf.namelist())
        self.assertIn("SESSION: 2026-0403_2013-0403_2025", (self.l4_dir / "all_histories.txt").read_text(encoding="utf-8"))

    def test_mid_zip_write_failure_leaves_existing_zip_intact_and_recovers(self):
        _seed_keepers(self.raw_dir, 10)
        first = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(first, _make_raw_session(ts_start="2026-04-01 08:00:00", ts_end="2026-04-01 08:10:00", tag="base"), age_seconds=30000)
        rep0 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep0["processed"], 1)
        zpath = self.l4_dir / "2026-04.zip"
        orig_zip_bytes = zpath.read_bytes()

        second = self.raw_dir / "model_responses_old_02.txt"
        third = self.raw_dir / "model_responses_old_03.txt"
        _write_with_mtime(second, _make_raw_session(ts_start="2026-04-02 09:00:00", ts_end="2026-04-02 09:10:00", tag="m2"), age_seconds=25000)
        _write_with_mtime(third, _make_raw_session(ts_start="2026-04-03 10:00:00", ts_end="2026-04-03 10:10:00", tag="m3"), age_seconds=20000)

        real_writestr = zipfile.ZipFile.writestr
        calls = {"n": 0}

        def failing_writestr(zf_self, zinfo_or_arcname, data, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("simulated mid-write I/O error")
            return real_writestr(zf_self, zinfo_or_arcname, data, *args, **kwargs)

        with mock.patch.object(zipfile.ZipFile, "writestr", failing_writestr):
            rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)

        self.assertEqual(rep1["processed"], 0)
        self.assertEqual(rep1["deleted_raw"], 0)
        self.assertTrue(second.exists() and third.exists())
        self.assertEqual(zpath.read_bytes(), orig_zip_bytes)
        with zipfile.ZipFile(zpath, "r") as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(zf.namelist(), ["0401_0800-0401_0810.txt"])

        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep2["processed"], 2)
        self.assertEqual(rep2["deleted_raw"], 2)
        self.assertFalse(second.exists() or third.exists())
        with zipfile.ZipFile(zpath, "r") as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(sorted(zf.namelist()), [
                "0401_0800-0401_0810.txt",
                "0402_0900-0402_0910.txt",
                "0403_1000-0403_1010.txt",
            ])

    def test_corrupt_existing_zip_member_crc_aborts_month_and_preserves_raw(self):
        _seed_keepers(self.raw_dir, 10)
        zpath = self.l4_dir / "2026-04.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as zf:
            zf.writestr("0401_0800-0401_0810.txt", b"GOOD_MEMBER_PAYLOAD_" * 20)
        raw_zip = bytearray(zpath.read_bytes())
        payload_idx = raw_zip.index(b"GOOD_MEMBER_PAYLOAD_")
        raw_zip[payload_idx + 5] ^= 0xFF
        zpath.write_bytes(bytes(raw_zip))

        with zipfile.ZipFile(zpath, "r") as zf:
            self.assertEqual(zf.testzip(), "0401_0800-0401_0810.txt")

        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="on_corrupt_zip"), age_seconds=20000)

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertEqual(rep["errors"], 1)
        self.assertTrue(target.exists())

    def test_transient_io_error_reading_zip_does_not_overwrite_existing(self):
        _seed_keepers(self.raw_dir, 10)
        first = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(first, _make_raw_session(ts_start="2026-04-01 08:00:00", ts_end="2026-04-01 08:10:00", tag="keepme"), age_seconds=30000)
        rep0 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep0["processed"], 1)

        second = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(second, _make_raw_session(ts_start="2026-04-02 09:00:00", ts_end="2026-04-02 09:10:00", tag="second"), age_seconds=20000)

        real_zip = zipfile.ZipFile

        def deny_read_zip(path, mode="r", *args, **kwargs):
            if mode == "r" and str(path).endswith("2026-04.zip"):
                raise PermissionError("transient zip read error")
            return real_zip(path, mode, *args, **kwargs)

        with mock.patch.object(cs.zipfile, "ZipFile", side_effect=deny_read_zip):
            rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep1["processed"], 0)
        self.assertEqual(rep1["errors"], 1)
        self.assertTrue(second.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertEqual(zf.namelist(), ["0401_0800-0401_0810.txt"])

    def test_same_minute_siblings_recover_cleanly_after_index_failure(self):
        _seed_keepers(self.raw_dir, 10)
        a = self.raw_dir / "model_responses_old_01.txt"
        b = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(a, _make_raw_session(tag="sib_a"), age_seconds=25000)
        _write_with_mtime(b, _make_raw_session(tag="sib_b"), age_seconds=20000)

        with mock.patch.object(cs, "_write_history_index_atomic", side_effect=OSError("index disk full")):
            rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)

        self.assertEqual(rep1["processed"], 0)
        self.assertEqual(rep1["deleted_raw"], 0)
        self.assertTrue(a.exists() and b.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertEqual(sorted(zf.namelist()), ["0403_2013-0403_2025.txt", "0403_2013-0403_2025_2.txt"])

        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] task sib_a", "[Agent] step sib_a"]),
            encoding="utf-8",
        )
        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep2["errors"], 0)
        self.assertEqual(rep2["processed"], 1)
        self.assertEqual(rep2["skipped"], 1)
        self.assertFalse(b.exists())
        self.assertTrue(a.exists())
        indexed = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertIn("2026-0403_2013-0403_2025", indexed)
        self.assertIn("2026-0403_2013-0403_2025_2", indexed)

    def test_cross_year_same_mmdd_hhmm_including_legacy_bare_index_key(self):
        _seed_keepers(self.raw_dir, 10)
        # Seed 2025-04.zip with an authentic compressed member whose history matches the legacy bare key,
        # plus an unrelated non-year backup-04.zip that MUST be ignored during bare-key ownership resolution.
        legacy_2025_body = _make_raw_session(
            ts_start="2025-04-03 20:13:06", ts_end="2025-04-03 20:25:10", tag="body2025", hist_tag="shared"
        ).encode("utf-8")
        with zipfile.ZipFile(self.l4_dir / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
            z25.writestr("0403_2013-0403_2025.txt", legacy_2025_body)
        with zipfile.ZipFile(self.l4_dir / "backup-04.zip", "w", zipfile.ZIP_DEFLATED) as zbak:
            zbak.writestr("0403_2013-0403_2025.txt", legacy_2025_body)
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] task shared", "[Agent] step shared"]),
            encoding="utf-8",
        )

        y26 = self.raw_dir / "model_responses_old_2026.txt"
        _write_with_mtime(
            y26,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="body2026", hist_tag="shared"),
            age_seconds=20000,
        )

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["errors"], 0)
        self.assertEqual(rep["processed"], 1)
        self.assertEqual(rep["deleted_raw"], 1)
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as z26:
            self.assertEqual(z26.namelist(), ["0403_2013-0403_2025.txt"])
        indexed = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertIn("0403_2013-0403_2025", indexed)
        self.assertEqual(indexed["2026-0403_2013-0403_2025"], ["[USER] task shared", "[Agent] step shared"])

    def test_ambiguous_bare_key_with_zero_zip_history_match_errors_and_preserves_raw(self):
        # Round 17 blocker 1: 2025 ZIP has sn.txt with NO matching history, while bare key holds 2026's history
        # (e.g., partial failure from old archiver). Must report ambiguity and preserve raw rather than guessing ownership.
        _seed_keepers(self.raw_dir, 10)
        with zipfile.ZipFile(self.l4_dir / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
            z25.writestr("0403_2013-0403_2025.txt", b"legacy 2025 session with no history block")
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] task shared", "[Agent] step shared"]),
            encoding="utf-8",
        )
        y26 = self.raw_dir / "model_responses_old_2026.txt"
        _write_with_mtime(
            y26,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="body2026", hist_tag="shared"),
            age_seconds=20000,
        )
        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["errors"], 1)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertTrue(y26.exists())
        self.assertFalse((self.l4_dir / "2026-04.zip").exists())

        # Round 18 P2-1: Even when 2026-04.zip + explicit year key match raw, an unmatched bare key must NOT be bypassed!
        _, p26, _, _ = cs._compress_session_to_memory(str(y26))
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "w", zipfile.ZIP_DEFLATED) as z26:
            z26.writestr("0403_2013-0403_2025.txt", p26)
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] unrelated bare", "[Agent] unrelated"])
            + "\n"
            + cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] task shared", "[Agent] step shared"]),
            encoding="utf-8",
        )
        rep_qual = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep_qual["errors"], 1)
        self.assertEqual(rep_qual["deleted_raw"], 0)
        self.assertTrue(y26.exists())

        # Round 18 P2-2: Non-ASCII digits ("２０２４-04.zip"), trailing newline ("2024-04.zip\n"),
        # and invalid UTF-8 bytes in a legacy ZIP member MUST NOT falsely satisfy bare-key ownership.
        for bad_name, bad_payload in (
            ("２０２４-04.zip", _make_raw_session(ts_start="2024-04-03 20:13:06", ts_end="2024-04-03 20:25:10", tag="wide", hist_tag="shared").encode("utf-8")),
            ("2024-04.zip\n", _make_raw_session(ts_start="2024-04-03 20:13:06", ts_end="2024-04-03 20:25:10", tag="nl", hist_tag="shared").encode("utf-8")),
        ):
            l4_bad = self.base / f"l4_bad_{len(bad_name)}"
            l4_bad.mkdir()
            with zipfile.ZipFile(l4_bad / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
                z25.writestr("0403_2013-0403_2025.txt", b"no history")
            with zipfile.ZipFile(l4_bad / bad_name, "w", zipfile.ZIP_DEFLATED) as zb:
                zb.writestr("0403_2013-0403_2025.txt", bad_payload)
            (l4_bad / "all_histories.txt").write_text(
                cs.format_history_block("0403_2013-0403_2025", ["[USER] task shared", "[Agent] step shared"]),
                encoding="utf-8",
            )
            rep_bad = cs.batch_process(str(self.raw_dir), l4_dir=str(l4_bad), dry_run=False, delete_raw=True)
            self.assertEqual(rep_bad["errors"], 1)
            self.assertEqual(rep_bad["deleted_raw"], 0)
            self.assertTrue(y26.exists())

        # Strict UTF-8 decoding in _resolve_bare_key_owner_year rejects corrupted member bytes (0xff != U+FFFD)
        l4_utf8 = self.base / "l4_bad_utf8"
        l4_utf8.mkdir()
        with zipfile.ZipFile(l4_utf8 / "2024-04.zip", "w", zipfile.ZIP_DEFLATED) as z24:
            z24.writestr("0403_2013-0403_2025.txt", b"<history>\n[USER] \xff\n[Agent] step\n</history>\n")
        (l4_utf8 / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] \ufffd", "[Agent] step"]),
            encoding="utf-8",
        )
        rep_utf8 = cs.batch_process(str(self.raw_dir), l4_dir=str(l4_utf8), dry_run=False, delete_raw=True)
        self.assertEqual(rep_utf8["errors"], 1)
        self.assertEqual(rep_utf8["deleted_raw"], 0)
        self.assertTrue(y26.exists())

        # Source directory PermissionError fails loud (and returns CLI exit code 1) instead of silently finding 0 files
        real_listdir = os.listdir

        def deny_src_listdir(path):
            if os.path.normpath(str(path)) == os.path.normpath(str(self.raw_dir)):
                raise PermissionError("cannot list raw dir")
            return real_listdir(path)

        with mock.patch.object(cs.os, "listdir", side_effect=deny_src_listdir):
            with self.assertRaises(PermissionError):
                cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False)
            with mock.patch.object(cs, "L4_DIR", str(self.l4_dir)):
                self.assertEqual(cs._cli_main([str(self.raw_dir), "--run"]), 1)

    def test_cross_year_rerun_with_retained_legacy_raw_is_idempotent(self):
        _seed_keepers(self.raw_dir, 10)
        # Retain 2025 raw log alongside its legacy 2025-04.zip and bare index key
        raw_2025 = self.raw_dir / "model_responses_old_2025.txt"
        raw_2025_txt = _make_raw_session(ts_start="2025-04-03 20:13:06", ts_end="2025-04-03 20:25:10", tag="cross_old")
        _write_with_mtime(raw_2025, raw_2025_txt, age_seconds=40000)
        _, payload_2025, _, _ = cs._compress_session_to_memory(str(raw_2025))
        with zipfile.ZipFile(self.l4_dir / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
            z25.writestr("0403_2013-0403_2025.txt", payload_2025)
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] task cross_old", "[Agent] step cross_old"]),
            encoding="utf-8",
        )

        # Add a 2026 session at the same MMDD_HHMM
        raw_2026 = self.raw_dir / "model_responses_old_2026.txt"
        _write_with_mtime(
            raw_2026,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="cross_new"),
            age_seconds=20000,
        )

        rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=False)
        self.assertEqual(rep1["errors"], 0)
        self.assertEqual(rep1["processed"], 1)
        self.assertEqual(rep1["new_sessions"], 1)
        self.assertEqual(rep1["skipped"], 1)
        idx1 = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertEqual(set(idx1), {"0403_2013-0403_2025", "2026-0403_2013-0403_2025"})

        # Unchanged rerun MUST NOT append a duplicate 2025-0403_2013-0403_2025 entry
        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=False)
        self.assertEqual(rep2["errors"], 0)
        self.assertEqual(rep2["processed"], 0)
        self.assertEqual(rep2["skipped"], 2)
        idx2 = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertEqual(idx2, idx1)

        # Round 16 P2-A: 2026 session at same MMDD_HHMM with NO history + retained 2025 legacy bare key
        # MUST NOT cause 2025 to lose bare-key ownership or append 2025-0403_2013-0403_2025.
        l4_nohist = self.base / "l4_nohist"
        l4_nohist.mkdir()
        raw_nohist_dir = self.base / "raw_nohist"
        raw_nohist_dir.mkdir()
        _seed_keepers(raw_nohist_dir, 10)
        r25 = raw_nohist_dir / "model_responses_old_2025.txt"
        _write_with_mtime(r25, raw_2025_txt, age_seconds=40000)
        with zipfile.ZipFile(l4_nohist / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
            z25.writestr("0403_2013-0403_2025.txt", payload_2025)
        (l4_nohist / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] task cross_old", "[Agent] step cross_old"]),
            encoding="utf-8",
        )
        r26_nohist = raw_nohist_dir / "model_responses_old_2026.txt"
        _write_with_mtime(
            r26_nohist,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="nohist26", with_history=False),
            age_seconds=20000,
        )
        rep_nh1 = cs.batch_process(str(raw_nohist_dir), l4_dir=str(l4_nohist), dry_run=False, delete_raw=False)
        self.assertEqual(rep_nh1["errors"], 0)
        self.assertEqual(rep_nh1["processed"], 1)
        rep_nh2 = cs.batch_process(str(raw_nohist_dir), l4_dir=str(l4_nohist), dry_run=False, delete_raw=False)
        self.assertEqual(rep_nh2["errors"], 0)
        self.assertEqual(rep_nh2["processed"], 0)
        self.assertEqual(rep_nh2["skipped"], 2)
        self.assertEqual(set(cs._parse_indexed_sessions(str(l4_nohist))), {"0403_2013-0403_2025"})

        # Round 16 P2-B: 2026 ZIP committed but index write failed (short write); retry with delete_raw=True
        # MUST NOT duplicate 2025 key or delete retained 2025 raw log!
        l4_rec = self.base / "l4_rec"
        l4_rec.mkdir()
        raw_rec_dir = self.base / "raw_rec"
        raw_rec_dir.mkdir()
        _seed_keepers(raw_rec_dir, 10)
        rec25 = raw_rec_dir / "model_responses_old_2025.txt"
        _write_with_mtime(rec25, raw_2025_txt, age_seconds=40000)
        with zipfile.ZipFile(l4_rec / "2025-04.zip", "w", zipfile.ZIP_DEFLATED) as z25:
            z25.writestr("0403_2013-0403_2025.txt", payload_2025)
        (l4_rec / "all_histories.txt").write_text(
            cs.format_history_block("0403_2013-0403_2025", ["[USER] task cross_old", "[Agent] step cross_old"]),
            encoding="utf-8",
        )
        rec26 = raw_rec_dir / "model_responses_old_2026.txt"
        _write_with_mtime(
            rec26,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="cross_new"),
            age_seconds=20000,
        )
        with mock.patch.object(cs, "_write_history_index_atomic", side_effect=OSError("index failed")):
            rep_fail = cs.batch_process(str(raw_rec_dir), l4_dir=str(l4_rec), dry_run=False, delete_raw=True)
        self.assertEqual(rep_fail["deleted_raw"], 0)
        self.assertTrue(rec25.exists() and rec26.exists())
        rep_ok = cs.batch_process(str(raw_rec_dir), l4_dir=str(l4_rec), dry_run=False, delete_raw=True)
        self.assertEqual(rep_ok["errors"], 0)
        self.assertEqual(rep_ok["processed"], 1)
        self.assertEqual(rep_ok["deleted_raw"], 1)
        self.assertTrue(rec25.exists())
        self.assertFalse(rec26.exists())
        self.assertEqual(set(cs._parse_indexed_sessions(str(l4_rec))), {"0403_2013-0403_2025", "2026-0403_2013-0403_2025"})

    def test_index_silent_short_write_aborts_replace_and_preserves_raw(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="short_write"), age_seconds=20000)

        real_open = open

        class _TruncatingWriter:
            def __init__(self, fh): self._fh = fh
            def __enter__(self): return self
            def __exit__(self, *a): return self._fh.__exit__(*a)
            def write(self, data): return self._fh.write(data[:-8])  # silently drop last 8 bytes
            def flush(self): return self._fh.flush()
            def fileno(self): return self._fh.fileno()

        def open_with_short_write(path, mode="r", *a, **kw):
            fh = real_open(path, mode, *a, **kw)
            if ".cs_hist_" in os.path.basename(str(path)) and "w" in mode:
                return _TruncatingWriter(fh)
            return fh

        with mock.patch("builtins.open", side_effect=open_with_short_write):
            rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertEqual(rep["errors"], 1)
        self.assertTrue(target.exists())
        self.assertFalse((self.l4_dir / "all_histories.txt").exists())

    def test_corrupt_or_conflicting_existing_index_raises_or_errors_and_preserves_raw(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        raw_txt = _make_raw_session(tag="idx_corrupt")
        _write_with_mtime(target, raw_txt, age_seconds=20000)

        # 1) Non-empty structurally corrupt UTF-8 index -> fails loud instead of silently treating as empty {}
        (self.l4_dir / "all_histories.txt").write_text("garbage without SESSION header\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertTrue(target.exists())

        # 2) Duplicate SESSION key (including trailing empty duplicate header at EOF) -> fails loud
        blk1 = cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] first"])
        blk2 = cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] second"])
        (self.l4_dir / "all_histories.txt").write_text(blk1 + "\n" + blk2, encoding="utf-8")
        with self.assertRaises(ValueError):
            cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertTrue(target.exists())

        eof_dup = blk1 + f"\n{'='*60}\nSESSION: 2026-0403_2013-0403_2025\n{'='*60}\n"
        (self.l4_dir / "all_histories.txt").write_text(eof_dup, encoding="utf-8")
        with self.assertRaises(ValueError):
            cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertTrue(target.exists())

        # 2b) Round 16 P1 #2-A: Malformed lines (garbage / SESSION:bad) inserted between blocks -> fails loud
        blk_other = cs.format_history_block("2026-0401_0800-0401_0810", ["[USER] ok"])
        for bad_mid in ("garbage line", "SESSION:bad"):
            (self.l4_dir / "all_histories.txt").write_text(blk_other + bad_mid + "\n" + blk1, encoding="utf-8")
            with self.assertRaises(ValueError):
                cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
            self.assertTrue(target.exists())

        # 3) Matching ZIP payload but conflicting existing index body -> records error, preserves raw & does not duplicate block
        _, payload, _, _ = cs._compress_session_to_memory(str(target))
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("0403_2013-0403_2025.txt", payload)
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] tampered index"]),
            encoding="utf-8",
        )
        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertEqual(rep["errors"], 1)
        self.assertTrue(target.exists())
        self.assertEqual((self.l4_dir / "all_histories.txt").read_text(encoding="utf-8").count("SESSION: 2026-0403_2013-0403_2025"), 1)

        # 4) Round 16 P1 #2-B: Matching ZIP payload with EMPTY history vs existing non-empty index -> records conflict error
        l4_empty = self.base / "l4_empty_conflict"
        l4_empty.mkdir()
        raw_empty_dir = self.base / "raw_empty_conflict"
        raw_empty_dir.mkdir()
        _seed_keepers(raw_empty_dir, 10)
        nohist_target = raw_empty_dir / "model_responses_old_02.txt"
        _write_with_mtime(
            nohist_target,
            _make_raw_session(ts_start="2026-04-04 10:00:00", ts_end="2026-04-04 10:10:00", tag="empty_hist", with_history=False),
            age_seconds=25000,
        )
        _, nh_payload, _, _ = cs._compress_session_to_memory(str(nohist_target))
        with zipfile.ZipFile(l4_empty / "2026-04.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("0404_1000-0404_1010.txt", nh_payload)
        (l4_empty / "all_histories.txt").write_text(
            cs.format_history_block("2026-0404_1000-0404_1010", ["[USER] stray"]),
            encoding="utf-8",
        )
        rep_empty = cs.batch_process(str(raw_empty_dir), l4_dir=str(l4_empty), dry_run=False, delete_raw=True)
        self.assertEqual(rep_empty["processed"], 0)
        self.assertEqual(rep_empty["skipped"], 0)
        self.assertEqual(rep_empty["deleted_raw"], 0)
        self.assertEqual(rep_empty["errors"], 1)
        self.assertTrue(nohist_target.exists())

    def test_unicode_line_separators_u2028_and_u2029_in_history_are_idempotent(self):
        _seed_keepers(self.raw_dir, 10)
        t28 = self.raw_dir / "model_responses_old_u2028.txt"
        t29 = self.raw_dir / "model_responses_old_u2029.txt"
        _write_with_mtime(
            t28,
            _make_raw_session(ts_start="2026-04-03 20:13:06", ts_end="2026-04-03 20:25:10", tag="u2028_body", hist_tag="before\u2028after"),
            age_seconds=25000,
        )
        _write_with_mtime(
            t29,
            _make_raw_session(ts_start="2026-04-04 11:00:00", ts_end="2026-04-04 11:10:00", tag="u2029_body", hist_tag="para\u2029break"),
            age_seconds=20000,
        )
        rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=False)
        self.assertEqual(rep1["errors"], 0)
        self.assertEqual(rep1["processed"], 2)
        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=False)
        self.assertEqual(rep2["errors"], 0)
        self.assertEqual(rep2["processed"], 0)
        self.assertEqual(rep2["skipped"], 2)
        idx = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertEqual(idx["2026-0403_2013-0403_2025"], ["[USER] task before\u2028after", "[Agent] step before\u2028after"])
        self.assertEqual(idx["2026-0404_1100-0404_1110"], ["[USER] task para\u2029break", "[Agent] step para\u2029break"])

    def test_lock_stat_permission_error_and_cli_nonzero_exit_on_errors(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="lock_stat_err"), age_seconds=20000)

        real_stat = os.stat

        def deny_lock_stat(path, *a, **kw):
            if str(path).endswith("model_responses_old_01.lock"):
                raise PermissionError("cannot stat lock dir")
            return real_stat(path, *a, **kw)

        with mock.patch.object(cs.os, "stat", side_effect=deny_lock_stat):
            rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["errors"], 1)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertTrue(target.exists())

        # CLI returns exit code 1 when batch_process reports errors (e.g. disk full) and 0 on clean run
        with mock.patch.object(cs, "L4_DIR", str(self.l4_dir)):
            with mock.patch.object(cs, "_write_zip_atomic", side_effect=OSError("disk full")):
                self.assertEqual(cs._cli_main([str(self.raw_dir), "--run"]), 1)
            self.assertEqual(cs._cli_main([str(self.raw_dir), "--run"]), 0)

    def test_concurrent_batch_processes_serialized_without_data_loss(self):
        _seed_keepers(self.raw_dir, 10)
        f1 = self.raw_dir / "model_responses_old_01.txt"
        f2 = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(f1, _make_raw_session(ts_start="2026-04-01 08:00:00", ts_end="2026-04-01 08:10:00", tag="c1"), age_seconds=25000)
        _write_with_mtime(f2, _make_raw_session(ts_start="2026-04-02 09:00:00", ts_end="2026-04-02 09:10:00", tag="c2"), age_seconds=20000)

        reports = []
        t1 = threading.Thread(target=lambda: reports.append(cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)))
        t2 = threading.Thread(target=lambda: reports.append(cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        self.assertEqual(len(reports), 2)
        self.assertFalse(f1.exists() or f2.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertIsNone(zf.testzip())
            self.assertEqual(sorted(zf.namelist()), [
                "0401_0800-0401_0810.txt",
                "0402_0900-0402_0910.txt",
            ])

    def test_archiver_lock_fails_loud_when_no_os_locking_backend(self):
        with mock.patch.object(cs, "fcntl", None), mock.patch.object(cs, "msvcrt", None):
            with self.assertRaises(RuntimeError):
                with cs._archiver_lock(str(self.l4_dir)):
                    pass

    def test_existing_lockfile_fresh_or_stale_blocks_archival_and_is_never_unlinked(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="stale_lock_present"), age_seconds=20000)
        lock_dir = self.raw_dir / ".locks"
        lock_dir.mkdir(exist_ok=True)
        lf = lock_dir / "model_responses_old_01.lock"
        lf.write_text('{"pid": 99999, "agent_id": "tui-old"}', encoding="utf-8")
        stale = time.time() - 600
        os.utime(lf, (stale, stale))

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["skipped"], 1)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertTrue(target.exists())
        self.assertTrue(lf.exists())
        self.assertEqual(json.loads(lf.read_text(encoding="utf-8"))["agent_id"], "tui-old")

    def test_truncated_index_header_only_is_not_treated_as_indexed(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="truncated_hdr"), age_seconds=20000)

        with mock.patch.object(cs, "_write_history_index_atomic", side_effect=OSError("fail")):
            cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        (self.l4_dir / "all_histories.txt").write_text(f"{'='*60}\nSESSION: 2026-0403_2013-0403_2025\n{'='*60}\n", encoding="utf-8")

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 1)
        self.assertEqual(rep["deleted_raw"], 1)
        self.assertFalse(target.exists())
        indexed = cs._parse_indexed_sessions(str(self.l4_dir))
        self.assertEqual(indexed["2026-0403_2013-0403_2025"], ["[USER] task truncated_hdr", "[Agent] step truncated_hdr"])

    def test_existing_index_without_zip_preserves_raw(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="orphan_idx"), age_seconds=20000)
        (self.l4_dir / "all_histories.txt").write_text(
            cs.format_history_block("2026-0403_2013-0403_2025", ["[USER] old"]),
            encoding="utf-8",
        )

        report = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(report["processed"], 0)
        self.assertEqual(report["deleted_raw"], 0)
        self.assertEqual(report["errors"], 1)
        self.assertTrue(target.exists())

    def test_same_name_different_content_preserves_both_zip_and_raw(self):
        _seed_keepers(self.raw_dir, 10)
        first = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(first, _make_raw_session(tag="first_payload"), age_seconds=25000)
        rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep1["processed"], 1)
        self.assertFalse(first.exists())

        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            orig_bytes = zf.read("0403_2013-0403_2025.txt")

        second = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(second, _make_raw_session(tag="conflicting_payload"), age_seconds=20000)
        rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)

        self.assertEqual(rep2["processed"], 0)
        self.assertEqual(rep2["deleted_raw"], 0)
        self.assertEqual(rep2["errors"], 1)
        self.assertTrue(second.exists())
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertEqual(zf.read("0403_2013-0403_2025.txt"), orig_bytes)

    def test_duplicate_identical_raw_in_same_batch_creates_single_archive_and_index(self):
        _seed_keepers(self.raw_dir, 10)
        content = _make_raw_session(tag="same_batch_dup")
        a = self.raw_dir / "model_responses_old_01.txt"
        b = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(a, content, age_seconds=25000)
        _write_with_mtime(b, content, age_seconds=20000)

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["errors"], 0)
        self.assertEqual(rep["new_sessions"], 1)
        self.assertEqual(rep["processed"], 2)
        self.assertEqual(rep["deleted_raw"], 2)
        with zipfile.ZipFile(self.l4_dir / "2026-04.zip", "r") as zf:
            self.assertEqual(zf.namelist(), ["0403_2013-0403_2025.txt"])
        hist_text = (self.l4_dir / "all_histories.txt").read_text(encoding="utf-8")
        self.assertEqual(hist_text.count("SESSION: 2026-0403_2013-0403_2025"), 1)

    def test_raw_modified_during_phase1_read_or_before_phase4_unlink_is_preserved(self):
        _seed_keepers(self.raw_dir, 10)
        # 1) Appended right after Phase 1 cutoff stat before read finishes
        p1_target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(p1_target, _make_raw_session(ts_start="2026-04-06 11:00:00", ts_end="2026-04-06 11:10:00", tag="p1_race"), age_seconds=25000)
        real_is_locked = cs._is_raw_locked

        def append_after_stat(fp):
            res = real_is_locked(fp)
            if str(fp) == str(p1_target):
                with open(p1_target, "a", encoding="utf-8") as fh:
                    fh.write("\n=== Prompt === 2026-04-06 12:00:00\nlive prompt after stat\n")
            return res

        with mock.patch.object(cs, "_is_raw_locked", side_effect=append_after_stat):
            rep1 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep1["deleted_raw"], 0)
        self.assertTrue(p1_target.exists())
        self.assertIn("live prompt after stat", p1_target.read_text(encoding="utf-8"))

        # 2) Appended after Phase 2 zip write before Phase 4 unlink
        p4_target = self.raw_dir / "model_responses_old_02.txt"
        _write_with_mtime(p4_target, _make_raw_session(tag="p4_race"), age_seconds=20000)
        real_write_zip = cs._write_zip_atomic

        def append_after_zip(zpath, existing_members, new_items):
            real_write_zip(zpath, existing_members, new_items)
            with open(p4_target, "a", encoding="utf-8") as fh:
                fh.write("\n=== Response === 2026-04-03 20:30:00\nappended after archival\n")

        with mock.patch.object(cs, "_write_zip_atomic", side_effect=append_after_zip):
            rep2 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep2["deleted_raw"], 0)
        self.assertEqual(rep2["errors"], 1)
        self.assertTrue(p4_target.exists())

        # 3) Lockfile appears between Phase 1 and Phase 4 -> Phase 4 skips unlink
        p4_locked = self.raw_dir / "model_responses_old_03.txt"
        _write_with_mtime(p4_locked, _make_raw_session(ts_start="2026-04-07 09:00:00", ts_end="2026-04-07 09:10:00", tag="p4_lock"), age_seconds=22000)

        def create_lock_after_zip(zpath, existing_members, new_items):
            real_write_zip(zpath, existing_members, new_items)
            lock_dir = self.raw_dir / ".locks"
            lock_dir.mkdir(exist_ok=True)
            (lock_dir / "model_responses_old_03.lock").write_text('{"pid": 12345}', encoding="utf-8")

        with mock.patch.object(cs, "_write_zip_atomic", side_effect=create_lock_after_zip):
            rep3 = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep3["deleted_raw"], 0)
        self.assertTrue(p4_locked.exists())

    def test_recent_invalid_and_too_small_in_candidate_set_are_preserved(self):
        _seed_keepers(self.raw_dir, 10, base_age=100)
        recent = self.raw_dir / "model_responses_03_recent.txt"
        too_small = self.raw_dir / "model_responses_02_small.txt"
        no_ts = self.raw_dir / "model_responses_01_nots.txt"
        _write_with_mtime(recent, _make_raw_session(ts_start="2026-04-08 09:00:00", ts_end="2026-04-08 09:05:00", tag="recent"), age_seconds=4000)
        _write_with_mtime(too_small, "=== Prompt === 2026-04-03 10:00:00\n=== USER ===\nhi\n=== Response === 2026-04-03 10:01:00\nok\n", age_seconds=25000)
        _write_with_mtime(no_ts, "no timestamp at all\n" * 400, age_seconds=30000)

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 0)
        self.assertEqual(rep["skipped"], 3)
        self.assertEqual(rep["deleted_raw"], 0)
        self.assertTrue(recent.exists() and too_small.exists() and no_ts.exists())

    def test_latest_ten_old_valid_files_retained_while_eleventh_archived(self):
        files = []
        for idx in range(11):
            p = self.raw_dir / f"model_responses_old_{idx:02d}.txt"
            _write_with_mtime(
                p,
                _make_raw_session(
                    ts_start=f"2026-04-01 10:{idx:02d}:00",
                    ts_end=f"2026-04-01 10:{idx:02d}:30",
                    tag=f"f{idx}",
                ),
                age_seconds=30000 - idx * 100,
            )
            files.append(p)

        rep = cs.batch_process(str(self.raw_dir), l4_dir=str(self.l4_dir), dry_run=False, delete_raw=True)
        self.assertEqual(rep["processed"], 1)
        self.assertEqual(rep["deleted_raw"], 1)
        self.assertFalse(files[0].exists())
        for p in files[1:]:
            self.assertTrue(p.exists())

    def test_dry_run_makes_strictly_zero_filesystem_writes(self):
        _seed_keepers(self.raw_dir, 10)
        target = self.raw_dir / "model_responses_old_01.txt"
        _write_with_mtime(target, _make_raw_session(tag="dry"), age_seconds=20000)
        fresh_l4 = self.base / "l4_dry_nonexistent"

        with mock.patch.object(cs.tempfile, "TemporaryDirectory", side_effect=AssertionError("dry_run must not create temp dirs")):
            report = cs.batch_process(str(self.raw_dir), l4_dir=str(fresh_l4), dry_run=True)
        self.assertEqual(report["processed"], 1)
        self.assertEqual(report["new_sessions"], 1)
        self.assertTrue(target.exists())
        self.assertFalse(fresh_l4.exists())


if __name__ == "__main__":
    unittest.main()
