"""Linear-time rewrites of regexes SonarCloud flagged as super-linear (S8786).

Each rewrite is checked two ways:

* against the pattern it replaced, on seeded random inputs, comparing what
  the caller sees (stripped groups, parsed results, split parts);
* on an adversarial input that made the old pattern backtrack for seconds or
  minutes, which must now finish well inside a second.
"""
from __future__ import annotations

import inspect
import itertools
import json
import random
import re
import time
from collections.abc import Callable

import pytest

from maestro_cli import cache, contracts, doctor, runners, skill_registry, symbols, utils, watch, worktree

_SEED = 20261227
_SAMPLES = 3000
_TIME_LIMIT_SEC = 1.0
_BIG = 50_000


def _random_strings(parts: list[str], max_parts: int, count: int = _SAMPLES) -> list[str]:
    rng = random.Random(_SEED)
    return ["".join(rng.choice(parts) for _ in range(rng.randint(0, max_parts))) for _ in range(count)]


def _elapsed(fn: Callable[[str], object], payload: str) -> float:
    start = time.perf_counter()
    fn(payload)
    return time.perf_counter() - start


def _groups(match: re.Match[str] | None) -> tuple[str | None, ...] | None:
    return match.groups() if match else None


# ---------------------------------------------------------------------------
# Same results as the old patterns
# ---------------------------------------------------------------------------


class TestSameResultsAsOldPatterns:
    def test_model_family_stem(self) -> None:
        def old(model: str) -> str:
            token = model.strip().lower().split(":", 1)[0]
            token = token.rsplit("/", 1)[-1]
            token = re.sub(r"[^a-z0-9]+", "-", token)
            token = re.sub(r"-?\d+(?:[a-z]+)?$", "", token).strip("-")
            return token or model.strip().lower()

        for s in _random_strings(list("abz0189-_:/ .X"), 20):
            assert cache._stem_model_family(s) == old(s), s

    def test_conventions_headings(self) -> None:
        old = re.compile(r"^#{1,6}\s+(.+?)\s*$")
        parts = ["#", "#", " ", "  ", "\t", "a", "b c", "\n", "\u00a0"]
        for s in _random_strings(parts, 24):
            for line in s.splitlines():
                old_m, new_m = old.match(line), contracts._HEADING_RE.match(line)
                assert (old_m and old_m.group(1).strip()) == (new_m and new_m.group(1).strip()), line

    @pytest.mark.parametrize(
        ("word", "word_re"),
        [
            ("passed", contracts._PASSED_WORD_RE),
            ("(?:failed|error)", contracts._FAILED_WORD_RE),
            ("(?:skipped|pending|deselected)", contracts._SKIPPED_WORD_RE),
        ],
    )
    def test_test_counts(self, word: str, word_re: re.Pattern[str]) -> None:
        old = rf"(\d+)\s+{word}"
        parts = ["1", "23", " ", "\n", "passed", "FAILED", "error", "skipped", "x", ",", "\u0663"]
        for s in _random_strings(parts, 16):
            old_m = re.search(old, s, re.IGNORECASE)
            expected = int(old_m.group(1)) if old_m else 0
            assert contracts._first_count_before(s, word_re) == expected, s

    def test_cli_version(self) -> None:
        old = re.compile(r"(\d+)\.(\d+)\.(\d+)")
        for s in _random_strings(["0", "1", "12", "180", ".", " ", "v", "-", "\n"], 14):
            assert _groups(old.search(s)) == _groups(doctor._CLI_VERSION_PATTERN.search(s)), s

    def test_test_session_block(self) -> None:
        old = r"={3,}[^\n]*test session starts[^\n]*\n[\s\S]*?(?:={3,}[^\n]*\n|$)"
        new_head = r"(?<!=)={3}(?=[^\n]*test session starts)[^\n]*\n"
        new_tail = r"[\s\S]*?(?:(?<!=)={3}[^\n]*\n|$)"
        source = inspect.getsource(runners._compact_context)
        assert new_head in source
        assert new_tail in source

        def tag(m: re.Match[str]) -> str:
            return f"<{m.span()}>"

        parts = ["=", "===", "=====", " test session starts ", "\n", "x", "1 passed", "FAILED"]
        for s in _random_strings(parts, 12):
            old_out = re.sub(old, tag, s, flags=re.IGNORECASE)
            assert re.sub(new_head + new_tail, tag, s, flags=re.IGNORECASE) == old_out, s

    def test_json_code_block(self) -> None:
        old = r"```(?:json)?\s*\n(.*?)\n```"

        def old_extract(s: str) -> object:
            m = re.search(old, s, re.DOTALL)
            if not m:
                return None
            try:
                data = json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
            return data if isinstance(data, dict) else None

        parts = ["```", "json", "\n", " ", "{}", '{"a": 1}', "[1]", "x", "\n\n"]
        for s in _random_strings(parts, 10):
            expected = old_extract(s)
            if expected is not None:
                assert runners._extract_json_from_text(s) == expected, s

    def test_batch_item_split(self) -> None:
        old = re.compile(r"^###\s*Item\s+\d+:\s*(.+)$", re.MULTILINE)
        parts = ["### Item 1:", "###Item 2:", " ", "\n", "\t", "name", "x", "\n\n"]
        for s in _random_strings(parts, 10):
            assert runners._BATCH_ITEM_DELIMITER_RE.split(s) == old.split(s), s

    def test_skill_frontmatter(self) -> None:
        old = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

        def old_parse(text: str) -> dict[str, str]:
            m = old.match(text)
            if not m:
                return {}
            result: dict[str, str] = {}
            for line in m.group(1).splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                colon = line.find(":")
                if colon < 1:
                    continue
                result[line[:colon].strip()] = line[colon + 1:].strip().strip('"').strip("'")
            return result

        parts = ["---", "\n", " ", "name: a", "description: b", "\n\n", "x", "#c"]
        for s in _random_strings(parts, 10):
            assert skill_registry._parse_frontmatter(s) == old_parse(s), s

    def test_java_and_c_symbols(self) -> None:
        old_java = re.compile(r"^\s*(?:public|private|protected|static|\s)*\s+\w+\s+(\w+)\s*\(")
        old_c = re.compile(r"^\s*typedef\s+.*\s+(\w+)\s*;")
        new_java = symbols._LANG_PATTERNS["java"][0][0]
        new_c = symbols._LANG_PATTERNS["c"][2][0]
        java_parts = ["public", "static", "private", " ", "  ", "\t", "void", "int", "foo", "(", "x"]
        c_parts = ["typedef", " ", "\t", "struct", "foo", "bar", ";", "*", "x"]
        # Callers pass single lines (splitlines), so no newline reaches these patterns.
        for line in _random_strings(java_parts, 9):
            assert _groups(old_java.match(line)) == _groups(new_java.match(line)), line
        for line in _random_strings(c_parts, 9):
            assert _groups(old_c.match(line)) == _groups(new_c.match(line)), line

    def test_git_status_file(self) -> None:
        old = re.compile(r"^\s*[MADRCU?!]{1,2}\s+(.+)$")
        for s in _random_strings(["M", "A", "??", " ", "  ", "\t", "file.py", "a b"], 7):
            line = s.strip()
            old_m, new_m = old.match(line), utils._GIT_STATUS_FILE_RE.match(line)
            assert (old_m and old_m.group(1).strip()) == (new_m and new_m.group(1).strip()), line

    def test_when_expression_exhaustive(self) -> None:
        old = re.compile(r"^(.+?)\s*(==|!=)\s*(.+)$")
        for chars in itertools.product("a=! \n", repeat=7):
            text = "".join(chars).strip()
            old_m = old.match(text)
            expected = old_m and (old_m.group(1).strip(), old_m.group(2), old_m.group(3).strip())
            parts = utils._split_when_expression(text)
            got = parts and (parts[0].strip(), parts[1], parts[2].strip())
            assert got == expected, text

    def test_fix_summary(self) -> None:
        old = re.compile(r"^FIX:\s*(.+)$", re.MULTILINE)

        def old_summary(log: str) -> str | None:
            m = old.search(log) if log else None
            if m is None:
                return None
            return watch._truncate_iteration_excerpt(
                m.group(1).strip(), max_chars=watch._FIX_SUMMARY_MAX_CHARS,
            )

        for s in _random_strings(["FIX:", "FIX: ", " ", "\n", "\t", "do x", "y"], 9):
            assert watch._extract_fix_summary(s) == old_summary(s), s

    def test_conflict_paths(self) -> None:
        def old(stdout: str) -> list[str]:
            found = []
            for line in f"{stdout}\n".splitlines():
                m = re.search(r"CONFLICT .* in (.+)$", line.strip())
                if m:
                    found.append(m.group(1).strip())
            return found

        parts = ["CONFLICT ", "(content): ", "Merge conflict", " in ", "in", " ", "a.py", "b c", "\n"]
        for s in _random_strings(parts, 9):
            assert worktree._parse_conflict_files(s, "") == old(s), s


# ---------------------------------------------------------------------------
# Linear on inputs that made the old patterns backtrack
# ---------------------------------------------------------------------------

_ADVERSARIAL: list[tuple[str, Callable[[str], object], str]] = [
    ("model family", cache._stem_model_family, "1" * _BIG + "-x"),
    ("heading", contracts._HEADING_RE.match, "# a" + " " * _BIG + "b"),
    ("cli version", doctor._CLI_VERSION_PATTERN.search, "1" * _BIG),
    ("test session", runners._compact_context, "=" * _BIG),
    ("json block", runners._extract_json_from_text, "```" + "\n" * _BIG + "x"),
    ("frontmatter", skill_registry._parse_frontmatter, "---" + "\n" * _BIG + "x"),
    ("c typedef", symbols._LANG_PATTERNS["c"][2][0].match, "typedef" + " " * _BIG + "x"),
    ("java method", symbols._LANG_PATTERNS["java"][0][0].match, " " * _BIG + "x"),
    ("when", utils._split_when_expression, "a" + " " * _BIG + "b"),
    ("fix line", watch._extract_fix_summary, ("FIX:" + " " * 100 + "\n") * 500),
    ("conflict", worktree._conflict_path, "CONFLICT " * 10_000),
    ("batch split", runners._BATCH_ITEM_DELIMITER_RE.split, "### Item 1:" + " " * _BIG),
]


@pytest.mark.parametrize(("name", "fn", "payload"), _ADVERSARIAL, ids=[c[0] for c in _ADVERSARIAL])
def test_adversarial_input_is_fast(name: str, fn: Callable[[str], object], payload: str) -> None:
    assert _elapsed(fn, payload) < _TIME_LIMIT_SEC, name


@pytest.mark.parametrize(
    "body",
    ["1" * _BIG, "1 " * _BIG, "1" + " " * _BIG + "x"],
    ids=["digit-run", "digit-space-pairs", "space-run"],
)
def test_test_counts_are_fast(body: str) -> None:
    start = time.perf_counter()
    for word_re in (contracts._PASSED_WORD_RE, contracts._FAILED_WORD_RE, contracts._SKIPPED_WORD_RE):
        contracts._first_count_before(body, word_re)
    assert time.perf_counter() - start < _TIME_LIMIT_SEC
