import copy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import legacy_llmcore
import llmcore
from frontends import continue_cmd
from plugins import shadow_model


def _make_compressible_history(n=12, tag_len=1200):
    body = "X" * tag_len
    history = []
    for i in range(n):
        if i % 2 == 0:
            history.append({
                "role": "user",
                "content": [{"type": "text", "text": f"u{i} <tool_result>{body}</tool_result>"}],
            })
        else:
            history.append({
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": body}],
            })
    return history


def _make_session(cls, name="s", *, interval=8, context_win=38000):
    sess = cls({
        "name": name,
        "apikey": "test-key",
        "apibase": "https://example.invalid",
        "model": "claude-sonnet-4-5" if cls is llmcore.NativeClaudeSession else "gpt-5",
        "context_win": context_win,
    })
    sess.cut_msg_interval = interval
    return sess


class TestCompressHistoryCadence(unittest.TestCase):
    def setUp(self):
        if hasattr(llmcore.compress_history_tags, "_cd"):
            delattr(llmcore.compress_history_tags, "_cd")

    def test_session_isolation(self):
        sess_a = _make_session(llmcore.NativeClaudeSession, "A", interval=8)
        sess_b = _make_session(llmcore.NativeClaudeSession, "B", interval=8)
        hist_a = _make_compressible_history()
        hist_b = _make_compressible_history()
        orig_a = copy.deepcopy(hist_a)
        orig_b = copy.deepcopy(hist_b)

        for _ in range(7):
            llmcore.trim_messages_history(hist_a, sess_a)
        self.assertEqual(hist_a, orig_a)

        llmcore.trim_messages_history(hist_b, sess_b)
        self.assertEqual(hist_b, orig_b)
        self.assertEqual(sess_b._cut_msg_cd, 1)

        llmcore.trim_messages_history(hist_a, sess_a)
        self.assertIn("...[Truncated]...", hist_a[0]["content"][0]["text"])
        self.assertEqual(hist_b, orig_b)

    def test_force_isolation(self):
        sess_a = _make_session(llmcore.NativeClaudeSession, "A", interval=8)
        sess_b = _make_session(llmcore.NativeClaudeSession, "B", interval=8)
        hist_a = _make_compressible_history()
        hist_b = _make_compressible_history()

        for _ in range(7):
            llmcore.trim_messages_history(hist_a, sess_a)
        llmcore.compress_history_tags(hist_b, keep_recent=4, force=True, state=sess_b)
        self.assertEqual(sess_b._cut_msg_cd, 0)
        self.assertEqual(sess_a._cut_msg_cd, 7)

        llmcore.trim_messages_history(hist_a, sess_a)
        self.assertIn("...[Truncated]...", hist_a[0]["content"][0]["text"])

    def test_force_resets_counter(self):
        sess = _make_session(llmcore.NativeClaudeSession, "A", interval=3)
        hist = _make_compressible_history()
        llmcore.trim_messages_history(hist, sess)
        llmcore.trim_messages_history(hist, sess)
        self.assertEqual(sess._cut_msg_cd, 2)

        llmcore.compress_history_tags(hist, keep_recent=4, force=True, state=sess)
        self.assertEqual(sess._cut_msg_cd, 0)

        hist2 = _make_compressible_history()
        orig = copy.deepcopy(hist2)
        llmcore.trim_messages_history(hist2, sess)
        llmcore.trim_messages_history(hist2, sess)
        self.assertEqual(hist2, orig)
        llmcore.trim_messages_history(hist2, sess)
        self.assertIn("...[Truncated]...", hist2[0]["content"][0]["text"])

    def test_interval_zero_and_negative(self):
        sess = _make_session(llmcore.NativeClaudeSession, "A", interval=0)
        hist = _make_compressible_history()
        orig = copy.deepcopy(hist)
        llmcore.trim_messages_history(hist, sess)
        self.assertEqual(hist, orig)

        sess_neg = _make_session(llmcore.NativeClaudeSession, "B", interval=-2)
        hist_neg = _make_compressible_history()
        llmcore.trim_messages_history(hist_neg, sess_neg)
        self.assertEqual(hist_neg, orig)

        out = llmcore.compress_history_tags(hist, keep_recent=4, force=True, interval=0, state=sess)
        self.assertIs(out, hist)
        self.assertIn("...[Truncated]...", hist[0]["content"][0]["text"])

    def test_legacy_signature_backward_compatible(self):
        hist = _make_compressible_history()
        orig = copy.deepcopy(hist)
        ret = llmcore.compress_history_tags(hist, 10, 800, False, 2)
        self.assertIs(ret, hist)
        self.assertEqual(hist, orig)
        ret2 = llmcore.compress_history_tags(hist, 10, 800, False, 2)
        self.assertIs(ret2, hist)
        self.assertIn("...[Truncated]...", hist[0]["content"][0]["text"])

    def test_backend_matrix_supports_per_session_state(self):
        backends = [
            _make_session(llmcore.NativeClaudeSession, "nc", interval=2),
            _make_session(llmcore.NativeOAISession, "no", interval=2),
            _make_session(legacy_llmcore.ClaudeSession, "lc", interval=2),
            _make_session(legacy_llmcore.LLMSession, "ll", interval=2),
        ]
        for b in backends:
            hist = _make_compressible_history()
            orig = copy.deepcopy(hist)
            llmcore.trim_messages_history(hist, b)
            self.assertEqual(hist, orig)
            self.assertEqual(b._cut_msg_cd, 1)
            llmcore.trim_messages_history(hist, b)
            self.assertIn("...[Truncated]...", hist[0]["content"][0]["text"])
            self.assertEqual(b._cut_msg_cd, 2)

    def test_mixin_facade_isolated_from_nodes_and_switches(self):
        n1 = _make_session(llmcore.NativeClaudeSession, "n1", interval=3)
        n2 = _make_session(llmcore.NativeClaudeSession, "n2", interval=3)
        n1._cut_msg_cd = 2
        n2._cut_msg_cd = 2
        c1 = types.SimpleNamespace(backend=n1)
        c2 = types.SimpleNamespace(backend=n2)
        mixin = llmcore.MixinSession([c1, c2], {"llm_nos": ["n1", "n2"]})
        self.assertEqual(mixin._cut_msg_cd, 0)

        mixin.history = _make_compressible_history()
        orig = copy.deepcopy(mixin.history)
        llmcore.trim_messages_history(mixin.history, mixin)
        self.assertEqual(mixin._cut_msg_cd, 1)
        self.assertEqual(mixin.history, orig)
        self.assertEqual(mixin._sessions[0]._cut_msg_cd, 2)
        self.assertEqual(mixin._sessions[1]._cut_msg_cd, 2)

        mixin._cur_idx = 1
        llmcore.trim_messages_history(mixin.history, mixin)
        self.assertEqual(mixin._cut_msg_cd, 2)
        self.assertEqual(mixin.history, orig)

        llmcore.trim_messages_history(mixin.history, mixin)
        self.assertEqual(mixin._cut_msg_cd, 3)
        self.assertIn("...[Truncated]...", mixin.history[0]["content"][0]["text"])
        self.assertEqual(mixin._sessions[0]._cut_msg_cd, 2)
        self.assertEqual(mixin._sessions[1]._cut_msg_cd, 2)

    def test_new_history_and_continue_reset_all_backends(self):
        sess_a = _make_session(llmcore.NativeClaudeSession, "A", interval=8)
        sess_b = _make_session(llmcore.NativeOAISession, "B", interval=8)
        sess_a._cut_msg_cd = 7
        sess_b._cut_msg_cd = 7
        client_a = llmcore.NativeToolClient(sess_a)
        client_b = llmcore.NativeToolClient(sess_b)
        agent = types.SimpleNamespace(
            abort=lambda: None,
            history=[{"role": "user", "content": "old"}],
            llmclient=client_a,
            llmclients=[client_a, client_b],
            handler=object(),
        )

        # /new resets all backends even if a pre-ask command appends a message before first ask()
        with mock.patch.object(continue_cmd, "_snapshot_current_log", return_value=None):
            continue_cmd.reset_conversation(agent)
        self.assertEqual(sess_a._cut_msg_cd, 0)
        self.assertEqual(sess_b._cut_msg_cd, 0)
        sess_a.history.append({"role": "user", "content": [{"type": "text", "text": "!pwd output"}]})
        llmcore.trim_messages_history(sess_a.history, sess_a)
        self.assertEqual(sess_a._cut_msg_cd, 1)

        # Restoring non-empty history via _replace_backend_history resets BOTH active and inactive backends
        sess_a._cut_msg_cd = 7
        sess_b._cut_msg_cd = 7
        restored = _make_compressible_history()
        orig = copy.deepcopy(restored)
        continue_cmd._replace_backend_history(agent, restored)
        self.assertEqual(sess_a._cut_msg_cd, 0)
        self.assertEqual(sess_b._cut_msg_cd, 0)
        sess_b.history = copy.deepcopy(restored)
        llmcore.trim_messages_history(sess_b.history, sess_b)
        self.assertEqual(sess_b._cut_msg_cd, 1)
        self.assertEqual(sess_b.history, orig)

        # Non-native degraded summary restore also resets all backends
        sess_a._cut_msg_cd = 7
        sess_b._cut_msg_cd = 7
        agent.history = []
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "legacy.txt"
            log_path.write_text(
                "=== Prompt === 2026-04-03 10:00:00\n"
                "=== USER ===\nhello legacy\n"
                "=== Response === 2026-04-03 10:01:00\nhi back\n",
                encoding="utf-8",
            )
            fake_mod = types.SimpleNamespace(
                _restore_text_pairs=lambda c: ["[USER]: hello legacy", "[Agent]: hi back"],
                _restore_native_history=lambda c: [],
            )
            with mock.patch.dict(sys.modules, {"chatapp_common": fake_mod}):
                msg, is_full = continue_cmd._load_history_into(agent, str(log_path))
                self.assertFalse(is_full)
                self.assertIn("降级恢复", msg)
                self.assertEqual(sess_a._cut_msg_cd, 0)
                self.assertEqual(sess_b._cut_msg_cd, 0)
                sess_a._cut_msg_cd = 7
                sess_b._cut_msg_cd = 7
                msg2, is_full2 = continue_cmd.restore(agent, str(log_path))
                self.assertFalse(is_full2)
                self.assertIn("降级恢复", msg2)
        self.assertEqual(sess_a._cut_msg_cd, 0)
        self.assertEqual(sess_b._cut_msg_cd, 0)

        # _clear_conversation_state also resets all backends
        sess_a._cut_msg_cd = 7
        sess_b._cut_msg_cd = 7
        continue_cmd._clear_conversation_state(agent)
        self.assertEqual(sess_a._cut_msg_cd, 0)
        self.assertEqual(sess_b._cut_msg_cd, 0)

    def test_shadow_model_does_not_affect_primary_cadence(self):
        primary_backend = _make_session(llmcore.NativeClaudeSession, "primary", interval=8)
        primary_backend.history = _make_compressible_history()
        for _ in range(7):
            llmcore.trim_messages_history(primary_backend.history, primary_backend)
        self.assertEqual(primary_backend._cut_msg_cd, 7)
        primary_snapshot = copy.deepcopy(primary_backend.history)
        primary_client = llmcore.NativeToolClient(primary_backend)
        primary_client.log_path = False

        shadow_backend = _make_session(llmcore.NativeClaudeSession, "shadow", interval=8)
        shadow_client = llmcore.NativeToolClient(shadow_backend)
        shadow_client.log_path = False

        def fake_raw_ask(messages):
            if False:
                yield ""
            return [{"type": "text", "text": "shadow ok"}]

        threads = []

        class SyncThread:
            def __init__(self, target, args=(), daemon=None, name=None):
                self._target, self._args = target, args
            def start(self):
                threads.append(self)
                self._target(*self._args)

        with mock.patch.object(shadow_model, "MODEL", "shadow"), \
             mock.patch.object(llmcore, "resolve_client", return_value=shadow_client), \
             mock.patch.object(llmcore, "_write_llm_log"), \
             mock.patch.object(shadow_backend, "raw_ask", side_effect=fake_raw_ask), \
             mock.patch.object(shadow_model, "Thread", SyncThread):
            shadow_model.shadow({
                "client": primary_client,
                "system_prompt": "sys",
                "messages": [{"role": "user", "content": "ping"}],
                "tools_schema": [],
                "turn": 7,
            })

        self.assertEqual(len(threads), 1)
        self.assertEqual(primary_backend._cut_msg_cd, 7)
        self.assertEqual(primary_backend.history, primary_snapshot)
        self.assertEqual(shadow_backend._cut_msg_cd, 1)


class TestCompressHistorySignaturesAndTruncation(unittest.TestCase):
    def test_signed_thinking_block_preserved_while_unsigned_truncated(self):
        long_text = "T" * 3000
        history = [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": long_text, "signature": "sig-abc123"},
                    {"type": "thinking", "thinking": long_text, "signature": ""},
                    {"type": "thinking", "thinking": long_text},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
        llmcore.compress_history_tags(history, keep_recent=1, max_len=800, force=True, state=types.SimpleNamespace())
        signed_block, empty_sig_block, unsigned_block = history[0]["content"]
        self.assertEqual(signed_block["thinking"], long_text)
        self.assertEqual(signed_block["signature"], "sig-abc123")
        self.assertIn("...[Truncated]...", empty_sig_block["thinking"])
        self.assertIn("...[Truncated]...", unsigned_block["thinking"])
        self.assertLess(len(unsigned_block["thinking"]), len(long_text))

    def test_gemini_signed_tool_use_preserved_while_unsigned_truncated(self):
        long_arg = "A" * 3000
        history = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_signed",
                        "name": "code_run",
                        "input": {"code": long_arg},
                        "_gemini_signature": "gem-sig-xyz",
                    },
                    {
                        "type": "tool_use",
                        "id": "call_unsigned",
                        "name": "code_run",
                        "input": {"code": long_arg},
                    },
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "next"}]},
        ]
        llmcore.compress_history_tags(history, keep_recent=1, max_len=800, force=True, state=types.SimpleNamespace())
        signed_tu, unsigned_tu = history[0]["content"]
        self.assertEqual(signed_tu["input"]["code"], long_arg)
        self.assertEqual(signed_tu["_gemini_signature"], "gem-sig-xyz")
        self.assertIn("...[Truncated]...", unsigned_tu["input"]["code"])
        self.assertLess(len(unsigned_tu["input"]["code"]), len(long_arg))

    def test_truncation_edge_cases_and_monotonicity(self):
        with self.assertRaises(ValueError):
            llmcore.compress_history_tags([], keep_recent=0, max_len=-1, force=True, state=types.SimpleNamespace())

        for max_len in (0, 1, 2, 3, 800):
            for n in (max_len, max_len + 1, max_len + 18, max_len + 20, max_len + 21, max_len + 100):
                s = "Z" * n
                history = [
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": s}]},
                    {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                ]
                before_cost = llmcore._message_cost(history[0])
                llmcore.compress_history_tags(history, keep_recent=1, max_len=max_len, force=True, state=types.SimpleNamespace())
                out = history[0]["content"][0]["content"]
                self.assertLessEqual(len(out), len(s), f"max_len={max_len} n={n} expanded len to {len(out)}")
                self.assertLessEqual(llmcore._message_cost(history[0]), before_cost, f"max_len={max_len} n={n} expanded cost")
                if max_len == 0 and n > 21:
                    self.assertEqual(out, "\n...[Truncated]...\n")

        empty_hist = [
            {"role": "user", "content": [{"type": "text", "text": "<history></history>"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        ]
        before = llmcore._message_cost(empty_hist[0])
        llmcore.compress_history_tags(empty_hist, keep_recent=1, max_len=800, force=True, state=types.SimpleNamespace())
        self.assertLessEqual(llmcore._message_cost(empty_hist[0]), before)


if __name__ == "__main__":
    unittest.main()
