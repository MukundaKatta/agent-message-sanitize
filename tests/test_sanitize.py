"""Unit tests for agent_message_sanitize.

These tests use the Python standard-library ``unittest`` framework only, so
they run with no third-party dependencies:

    python3 -m unittest discover -s tests
"""

import os
import sys
import unittest

# Make the ``src/`` layout package importable without an editable install,
# so the suite runs with the standard library only.
_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from agent_message_sanitize import (  # noqa: E402
    ROLE_ALIASES,
    VALID_BLOCK_TYPES,
    SanitizeResult,
    clean_messages,
    drop_empty,
    normalize_roles,
    sanitize_messages,
)


class TestBasicSanitize(unittest.TestCase):
    def test_sanitize_returns_result(self):
        r = sanitize_messages([{"role": "user", "content": "hi"}])
        self.assertIsInstance(r, SanitizeResult)

    def test_clean_messages_unchanged(self):
        msgs = [{"role": "user", "content": "hello"}]
        r = sanitize_messages(msgs)
        self.assertEqual(r.messages, [{"role": "user", "content": "hello"}])
        self.assertTrue(r.ok)

    def test_empty_list(self):
        r = sanitize_messages([])
        self.assertEqual(r.messages, [])
        self.assertTrue(r.ok)

    def test_preserves_multi_turn(self):
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "thanks"},
        ]
        r = sanitize_messages(msgs)
        self.assertEqual(len(r.messages), 3)

    def test_does_not_mutate_input(self):
        original = {"role": "human", "content": "hi"}
        msgs = [original]
        sanitize_messages(msgs)
        # Role alias was normalized in the output, but the caller's dict and
        # list must be left untouched.
        self.assertEqual(original["role"], "human")
        self.assertEqual(msgs, [{"role": "human", "content": "hi"}])


class TestNoneContentRemoval(unittest.TestCase):
    def test_remove_none_content(self):
        msgs = [
            {"role": "user", "content": None},
            {"role": "user", "content": "valid"},
        ]
        r = sanitize_messages(msgs)
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(r.removed_count, 1)

    def test_keep_none_content_when_disabled(self):
        msgs = [{"role": "user", "content": None}]
        r = sanitize_messages(msgs, remove_none_content=False)
        self.assertEqual(len(r.messages), 1)

    def test_none_content_adds_warning(self):
        msgs = [{"role": "user", "content": None}]
        r = sanitize_messages(msgs)
        self.assertTrue(any("None content" in w for w in r.warnings))


class TestEmptyContentRemoval(unittest.TestCase):
    def test_remove_empty_string_content(self):
        r = sanitize_messages([{"role": "user", "content": ""}])
        self.assertEqual(r.removed_count, 1)

    def test_remove_whitespace_only_content(self):
        r = sanitize_messages([{"role": "user", "content": "   "}])
        self.assertEqual(r.removed_count, 1)

    def test_remove_empty_list_content(self):
        r = sanitize_messages([{"role": "user", "content": []}])
        self.assertEqual(r.removed_count, 1)

    def test_keep_empty_content_when_disabled(self):
        msgs = [{"role": "user", "content": ""}]
        r = sanitize_messages(msgs, remove_empty_content=False)
        self.assertEqual(len(r.messages), 1)


class TestRoleNormalization(unittest.TestCase):
    def test_human_to_user(self):
        r = sanitize_messages([{"role": "human", "content": "hi"}])
        self.assertEqual(r.messages[0]["role"], "user")
        self.assertGreaterEqual(r.modified_count, 1)

    def test_ai_to_assistant(self):
        r = sanitize_messages([{"role": "ai", "content": "hello"}])
        self.assertEqual(r.messages[0]["role"], "assistant")

    def test_bot_to_assistant(self):
        r = sanitize_messages([{"role": "bot", "content": "hello"}])
        self.assertEqual(r.messages[0]["role"], "assistant")

    def test_model_to_assistant(self):
        r = sanitize_messages([{"role": "model", "content": "hi"}])
        self.assertEqual(r.messages[0]["role"], "assistant")

    def test_normalize_roles_false(self):
        r = sanitize_messages(
            [{"role": "human", "content": "hi"}], normalize_roles=False
        )
        self.assertEqual(r.messages[0]["role"], "human")

    def test_case_insensitive(self):
        r = sanitize_messages([{"role": "HUMAN", "content": "hi"}])
        self.assertEqual(r.messages[0]["role"], "user")

    def test_known_role_unchanged(self):
        r = sanitize_messages([{"role": "user", "content": "hi"}])
        self.assertEqual(r.messages[0]["role"], "user")
        self.assertTrue(r.ok)

    def test_non_string_role_preserved(self):
        r = sanitize_messages([{"role": 123, "content": "x"}])
        self.assertEqual(r.messages[0]["role"], 123)


class TestContentBlockSanitization(unittest.TestCase):
    def test_empty_text_block_removed(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "real content"},
                ],
            }
        ]
        r = sanitize_messages(msgs)
        self.assertEqual(len(r.messages[0]["content"]), 1)

    def test_whitespace_text_block_drops_message(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": "   "}]}]
        r = sanitize_messages(msgs)
        self.assertEqual(r.removed_count, 1)

    def test_non_dict_block_removed(self):
        msgs = [
            {
                "role": "user",
                "content": ["not a dict", {"type": "text", "text": "valid"}],
            }
        ]
        r = sanitize_messages(msgs)
        self.assertEqual(len(r.messages[0]["content"]), 1)

    def test_allowed_block_types_filters(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "source": {}},
                ],
            }
        ]
        r = sanitize_messages(msgs, allowed_block_types=frozenset({"text"}))
        self.assertEqual(len(r.messages[0]["content"]), 1)
        self.assertEqual(r.messages[0]["content"][0]["type"], "text")

    def test_all_blocks_removed_drops_message(self):
        msgs = [{"role": "user", "content": [{"type": "text", "text": ""}]}]
        r = sanitize_messages(msgs)
        self.assertEqual(r.removed_count, 1)
        self.assertEqual(len(r.messages), 0)

    def test_kept_blocks_use_default_valid_types(self):
        # All canonical block types should be accepted by default.
        blocks = [{"type": t, "text": "x"} for t in VALID_BLOCK_TYPES]
        msgs = [{"role": "user", "content": blocks}]
        r = sanitize_messages(msgs, allowed_block_types=VALID_BLOCK_TYPES)
        self.assertEqual(len(r.messages[0]["content"]), len(VALID_BLOCK_TYPES))


class TestNonDictMessages(unittest.TestCase):
    def test_non_dict_message_dropped(self):
        msgs = ["not a dict", {"role": "user", "content": "ok"}]
        r = sanitize_messages(msgs)
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(r.removed_count, 1)


class TestRemoveUnknownKeys(unittest.TestCase):
    def test_remove_unknown_keys(self):
        msgs = [{"role": "user", "content": "hi", "metadata": {"id": 1}}]
        r = sanitize_messages(msgs, remove_unknown_keys=True)
        self.assertEqual(set(r.messages[0].keys()), {"role", "content"})

    def test_keep_keys_custom(self):
        msgs = [{"role": "user", "content": "hi", "name": "Alice"}]
        r = sanitize_messages(
            msgs,
            remove_unknown_keys=True,
            keep_keys=frozenset({"role", "content", "name"}),
        )
        self.assertIn("name", r.messages[0])

    def test_no_change_when_only_known_keys(self):
        msgs = [{"role": "user", "content": "hi"}]
        r = sanitize_messages(msgs, remove_unknown_keys=True)
        self.assertTrue(r.ok)


class TestCollapseAdjacentSameRole(unittest.TestCase):
    def test_collapse_string(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 1)
        self.assertIn("first", r.messages[0]["content"])
        self.assertIn("second", r.messages[0]["content"])

    def test_different_roles_not_merged(self):
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 2)

    def test_three_same_role(self):
        msgs = [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 1)

    def test_separator(self):
        msgs = [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        ]
        r = sanitize_messages(
            msgs, collapse_adjacent_same_role=True, collapse_separator="---"
        )
        self.assertIn("---", r.messages[0]["content"])

    def test_list_content(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
            {"role": "user", "content": [{"type": "text", "text": "b"}]},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(len(r.messages[0]["content"]), 2)

    def test_str_then_list(self):
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": [{"type": "text", "text": "b"}]},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(
            r.messages[0]["content"],
            [{"type": "text", "text": "hello"}, {"type": "text", "text": "b"}],
        )

    def test_list_then_str(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "a"}]},
            {"role": "user", "content": "bye"},
        ]
        r = sanitize_messages(msgs, collapse_adjacent_same_role=True)
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(
            r.messages[0]["content"],
            [{"type": "text", "text": "a"}, {"type": "text", "text": "bye"}],
        )

    def test_does_not_mutate_input_list_content(self):
        original = [{"type": "text", "text": "a"}]
        msgs = [
            {"role": "user", "content": original},
            {"role": "user", "content": [{"type": "text", "text": "b"}]},
        ]
        sanitize_messages(msgs, collapse_adjacent_same_role=True)
        # The caller's original block list must not grow.
        self.assertEqual(len(original), 1)

    def test_collapse_preserves_surviving_content_with_none(self):
        # Regression test: when None content is kept and then collapsed with a
        # following same-role string, the string must NOT be silently dropped.
        msgs = [
            {"role": "user", "content": None},
            {"role": "user", "content": "hi"},
        ]
        r = sanitize_messages(
            msgs,
            remove_none_content=False,
            remove_empty_content=False,
            collapse_adjacent_same_role=True,
        )
        self.assertEqual(len(r.messages), 1)
        self.assertEqual(r.messages[0]["content"], "hi")

    def test_collapse_empty_result_unchanged(self):
        r = sanitize_messages([], collapse_adjacent_same_role=True)
        self.assertEqual(r.messages, [])


class TestSanitizeResult(unittest.TestCase):
    def test_len(self):
        r = sanitize_messages([{"role": "user", "content": "hi"}])
        self.assertEqual(len(r), 1)

    def test_ok_true(self):
        r = sanitize_messages([{"role": "user", "content": "hi"}])
        self.assertTrue(r.ok)

    def test_ok_false_when_modified(self):
        r = sanitize_messages([{"role": "human", "content": "hi"}])
        self.assertFalse(r.ok)

    def test_ok_false_when_removed(self):
        r = sanitize_messages([{"role": "user", "content": None}])
        self.assertFalse(r.ok)

    def test_default_fields(self):
        r = SanitizeResult(messages=[])
        self.assertEqual(r.removed_count, 0)
        self.assertEqual(r.modified_count, 0)
        self.assertEqual(r.warnings, [])
        self.assertTrue(r.ok)


class TestConvenienceFunctions(unittest.TestCase):
    def test_clean_messages_returns_list(self):
        result = clean_messages([{"role": "user", "content": "hi"}])
        self.assertIsInstance(result, list)

    def test_drop_empty_removes_none(self):
        msgs = [
            {"role": "user", "content": None},
            {"role": "user", "content": "ok"},
        ]
        self.assertEqual(len(drop_empty(msgs)), 1)

    def test_drop_empty_does_not_normalize_roles(self):
        result = drop_empty([{"role": "human", "content": "hi"}])
        self.assertEqual(result[0]["role"], "human")

    def test_normalize_roles_fn(self):
        result = normalize_roles([{"role": "human", "content": "hi"}])
        self.assertEqual(result[0]["role"], "user")

    def test_normalize_roles_fn_keeps_empty(self):
        # normalize_roles() should not drop empty content.
        result = normalize_roles([{"role": "human", "content": ""}])
        self.assertEqual(len(result), 1)


class TestExportedConstants(unittest.TestCase):
    def test_role_aliases_exported(self):
        self.assertIn("human", ROLE_ALIASES)
        self.assertEqual(ROLE_ALIASES["human"], "user")

    def test_valid_block_types_exported(self):
        self.assertIn("text", VALID_BLOCK_TYPES)
        self.assertIn("tool_use", VALID_BLOCK_TYPES)


if __name__ == "__main__":
    unittest.main()
