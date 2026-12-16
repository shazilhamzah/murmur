"""Turn raw Whisper output into the text that gets typed.

Pure and deterministic. Stages run in the order the contract sets:
fillers, then voice commands, then replacements, then whitespace and
punctuation cleanup, then capitalization, then the trailing space.

Voice-command rules (kept conservative, because a false positive edits
what the user actually said):

* Phrases match whole words, case-insensitively. Punctuation Whisper puts
  next to a punctuation command is absorbed (``"Hello, comma, how"`` becomes
  ``"Hello, how"``). Newline commands keep a sentence end that comes before
  them and drop a comma.
* Every command is skipped when a determiner or possessive comes right before
  it (``"a new line of shoes"``, ``"the period"``, ``"add a comma"``,
  ``"our new paragraph"``). That means the phrase is being used as a noun.
* ``period`` / ``full stop`` are the most ambiguous ("the trial period ends
  in May"). They only count as a command when they end the utterance, or
  Whisper put sentence punctuation right after them, or another command or a
  capitalised word (other than ``I``) follows. They do not count straight
  after a determiner or a common noun modifier ("the period", "trial period",
  "a difficult period"). ``"thanks for the update period."`` IS a command:
  sentences ending in a noun phrase are the main reason people say "period".
* ``coma`` is treated as ``comma`` (small models often spell it that way). The
  determiner rule keeps "in a coma" intact.
* ``colon`` is ignored before medical words ("colon cancer"). ``new line`` is
  ignored before "of". ``comma`` is ignored before "separated" or
  "delimited".
* ``scratch that`` deletes back to the previous sentence boundary
  (``. ! ? ;`` or a newline) inside this utterance. With nothing before it,
  only the phrase is removed. It does not count after a modal or "to"
  ("I need to scratch that itch") or before itch, off, out, from or surface.
* ``em dash`` gives `` — ``. A bare ``dash`` is NOT a command ("a quick dash
  to the store").
"""

from __future__ import annotations

import re
from functools import lru_cache
try:  # typing only; postprocess must stay importable without the app
    from .config import Config  # noqa: F401
except Exception:  # pragma: no cover
    Config = object  # type: ignore[misc,assignment]

# Placeholders for quotes so cleanup can space them by direction.
_OQ, _CQ = "", ""

# ── Fillers ──────────────────────────────────────────────────────────────────

_FILLER_RE = re.compile(
    r"(?P<pre>,\s*)?"
    r"(?<![\w'’-])(?<!\d )"
    r"(?P<f>u+m+|u+h+m*|e+r+m+|er|a+h+|h+m+|m{2,})"
    r"(?![\w'’-])"
    r"(?P<post>\s*(?:\.{3}|…|[,;]|[.!?]+))?",
    re.IGNORECASE,
)


def _remove_fillers(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        word = m.group("f")
        if len(word) >= 2 and word.isupper() and not text.isupper():
            return m.group(0)  # "ER" (emergency room), not a filler
        pre = m.group("pre") or ""
        post = (m.group("post") or "").strip()
        before = text[: m.start()].rstrip()
        after = text[m.end():].strip()
        if post in (",", ";", "...", "…"):
            return pre or " "
        if post:  # sentence punctuation
            if not before or before[-1] in ".!?\n":
                return " "
            return post
        if not after:
            return ""
        return pre or " "

    return _FILLER_RE.sub(repl, text)


# ── Voice commands ───────────────────────────────────────────────────────────

_DETERMINERS = frozenset(
    "a an the these those my your his her its our their every each "
    "any some no another".split()
)
_PERIOD_NOUN_MODIFIERS = frozenset(
    "trial time grace waiting notice billing transition transitional reporting "
    "probation probationary cooling rest class free test holiday given same "
    "short long extended initial certain specified introductory warranty "
    "payment pay accounting fiscal school study sleeping incubation "
    "refractory dark menstrual historical classical victorian difficult hard "
    "tough busy quiet brief prolonged lengthy entire whole specific particular "
    "limited set fixed six-month three-month one-year two-week".split()
)
_COMMA_NOUN_MODIFIERS = frozenset("oxford serial trailing extra missing inverted".split())
_COLON_FOLLOWERS = frozenset(
    "cancer cleanse cleansing health polyp polyps surgery exam screening".split()
)
_SCRATCH_BLOCK_BEFORE = frozenset(
    "to can could will would should must might may never don't didn't doesn't "
    "won't can't cannot not".split()
)
_SCRATCH_BLOCK_AFTER = frozenset("itch off out from surface".split())

# phrase -> (kind, output). kind: punct | newline | open | close | dash | scratch
_COMMANDS: dict[str, tuple[str, str]] = {
    "new paragraph": ("newline", "\n\n"),
    "new line": ("newline", "\n"),
    "newline": ("newline", "\n"),
    "period": ("punct", "."),
    "full stop": ("punct", "."),
    "comma": ("punct", ","),
    "coma": ("punct", ","),  # tiny/base often spell the spoken word this way
    "question mark": ("punct", "?"),
    "exclamation mark": ("punct", "!"),
    "exclamation point": ("punct", "!"),
    "semicolon": ("punct", ";"),
    "semi colon": ("punct", ";"),
    "colon": ("punct", ":"),
    "open paren": ("open", "("),
    "open parenthesis": ("open", "("),
    "left paren": ("open", "("),
    "close paren": ("close", ")"),
    "close parenthesis": ("close", ")"),
    "right paren": ("close", ")"),
    "open quote": ("open", _OQ),
    "begin quote": ("open", _OQ),
    "close quote": ("close", _CQ),
    "end quote": ("close", _CQ),
    "em dash": ("dash", " — "),
    "scratch that": ("scratch", ""),
}


def _phrase_pattern(phrase: str) -> str:
    return r"[\s-]+".join(re.escape(w) for w in phrase.split())


_CMD_RE = re.compile(
    r"(?<![\w'’-])(?P<cmd>"
    + "|".join(_phrase_pattern(p) for p in sorted(_COMMANDS, key=len, reverse=True))
    + r")(?![\w'’-])",
    re.IGNORECASE,
)
_PUNCT_CHARS = ",.;:!?…"
_LEADING_PUNCT_RE = re.compile(r"^\s*[,.;:!?…]+")
_TRAILING_PUNCT_RE = re.compile(r"[,.;:!?…]+\s*$")
_WORD_RE = re.compile(r"[A-Za-z][\w'’]*")


def _key(raw: str) -> str:
    return " ".join(re.split(r"[\s-]+", raw.lower()))


def _prev_words(text: str, n: int) -> list[str]:
    """Up to n words directly before the command, nearest last; stops at punctuation."""
    tail = re.split(r"[,.;:!?\n()\"]", text[-80:])[-1]
    return [w.lower() for w in _WORD_RE.findall(tail)][-n:]


def _next_word(text: str) -> str:
    m = _WORD_RE.match(text.lstrip(" \t,;:"))
    return m.group(0) if m else ""


def _starts_with_command(text: str) -> bool:
    return bool(_CMD_RE.match(text.lstrip(" \t" + _PUNCT_CHARS)))


def _is_command(key: str, kind: str, before: str, after: str) -> bool:
    prev = (_prev_words(before, 1) or [""])[0]
    if prev in _DETERMINERS:
        return False
    nxt = _next_word(after)
    nxt_l = nxt.lower()
    if key in ("period", "full stop"):
        if prev in _PERIOD_NOUN_MODIFIERS:  # "trial period", "a difficult period"
            return False
        rest = after.lstrip()
        if not rest or rest[0] in ".!?\n" or _starts_with_command(after):
            return True
        if nxt and nxt[0].isupper() and nxt_l not in ("i", "i'm", "i'll", "i've", "i'd"):
            # Whisper capitalising the next word suggests a sentence boundary,
            # but only if no comma sits in between.
            return not rest.startswith(",")
        return False
    if key in ("question mark", "exclamation mark", "exclamation point") and \
            _DETERMINERS.intersection(_prev_words(before, 2)):
        return False  # "a big question mark"
    if key == "comma" and prev in _COMMA_NOUN_MODIFIERS:
        return False
    if key == "colon" and nxt_l in _COLON_FOLLOWERS:
        return False
    if key in ("new line", "newline") and nxt_l == "of":
        return False
    if key == "comma" and nxt_l in ("separated", "delimited"):
        return False
    if kind == "scratch":
        if prev in _SCRATCH_BLOCK_BEFORE or prev.endswith("n't"):
            return False
        if nxt_l in _SCRATCH_BLOCK_AFTER:
            return False
    return True


_BOUNDARY_RE = re.compile(r"[.!?;\n]")


def _scratch(out: str) -> str:
    """Delete back to the previous sentence boundary."""
    body = out.rstrip(" \t,;:" )
    # ignore the boundary that ends the sentence being deleted
    body = body.rstrip(".!?")
    cut = max((m.end() for m in _BOUNDARY_RE.finditer(body)), default=0)
    return out[:cut]


def _apply_commands(text: str) -> str:
    out = ""
    pos = 0
    lowercase_next = False
    for m in _CMD_RE.finditer(text):
        if m.start() < pos:
            continue
        key = _key(m.group("cmd"))
        kind, value = _COMMANDS[key]
        before_full = out + text[pos:m.start()]
        after = text[m.end():]
        if not _is_command(key, kind, before_full, after):
            continue
        segment = text[pos:m.start()]
        if lowercase_next:
            segment = _lower_first(segment)
            lowercase_next = False
        # absorb punctuation Whisper put before the command (only Whisper's,
        # never what an earlier command produced)
        if kind in ("punct", "close", "dash"):
            segment = _TRAILING_PUNCT_RE.sub("", segment)
        elif kind == "newline":
            segment = re.sub(r"[,;:]+\s*$", "", segment.rstrip())
        out += segment
        # absorb punctuation Whisper put after the command
        lead = _LEADING_PUNCT_RE.match(after)
        absorbed = lead.group(0).strip() if lead else ""
        pos = m.end() + (lead.end() if lead else 0)

        if kind == "scratch":
            out = _scratch(out)
            if out and not out.endswith((" ", "\n")):
                out += " "
            lowercase_next = False
            continue
        if kind == "punct":
            out = out.rstrip() + value + " "
            if value in ",;:" and any(c in ".!?" for c in absorbed):
                lowercase_next = True
        elif kind == "newline":
            out = out.rstrip(" \t") + value
        elif kind == "open":
            out = out.rstrip() + (" " if out.strip() else "") + value
        elif kind == "close":
            out = out.rstrip() + value + " "
        elif kind == "dash":
            out = out.rstrip() + value
            if any(c in ".!?" for c in absorbed):
                lowercase_next = True
    tail = text[pos:]
    if lowercase_next:
        tail = _lower_first(tail)
    return out + tail


def _lower_first(segment: str) -> str:
    m = re.match(r"(\s*)([A-Z])([a-z][\w'’]*)", segment)
    if not m or m.group(2) + m.group(3) in ("I", "I'm", "I'll", "I've", "I'd"):
        return segment
    return m.group(1) + m.group(2).lower() + segment[m.end(2):]


# ── Replacements ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def _replacement_regex(items: tuple[tuple[str, str], ...]) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    mapping: dict[str, str] = {}
    for src, dst in items:
        k = _key(src.strip())
        if k:
            mapping[k] = dst
    if not mapping:
        return None, mapping
    alts = "|".join(_phrase_pattern(k) for k in sorted(mapping, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alts + r")(?!\w)", re.IGNORECASE), mapping


def _apply_replacements(text: str, replacements: dict[str, str]) -> str:
    if not replacements:
        return text
    items = tuple(sorted((str(k), str(v)) for k, v in replacements.items()))
    regex, mapping = _replacement_regex(items)
    if regex is None:
        return text
    return regex.sub(lambda m: mapping.get(_key(m.group(0)), m.group(0)), text)


# ── Cleanup ──────────────────────────────────────────────────────────────────

def _cleanup(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    # no space before terminal-ish punctuation (but keep " .env", " .NET")
    t = re.sub(r" +([,.;:!?…]+)(?=[\s\"')\]" + _CQ + r"]|$)", r"\1", t)
    # a weaker mark directly before a stronger one: "word,." becomes "word."
    t = re.sub(r"[,;:]+(?=[.!?])", "", t)
    t = re.sub(r"([,;:])[,;:]+", r"\1", t)
    t = re.sub(r"(?<!\.)\.\.(?!\.)", ".", t)  # ".." but not an ellipsis
    # punctuation stuck at the start of the text or a line is noise
    t = re.sub(r"(^|\n)[ ,;:.]+(?=\S)", r"\1", t)
    # single space after , ; ! ? when jammed against a letter (not . or :
    # because of URLs, abbreviations, times and code)
    t = re.sub(r"(?<=[A-Za-z\"')" + _CQ + r"])([,;!?])(?=[A-Za-z(" + _OQ + r"])", r"\1 ", t)
    # brackets and quotes
    t = re.sub(r"\( +", "(", t)
    t = re.sub(r" +\)", ")", t)
    t = re.sub(_OQ + r" +", _OQ, t)
    t = re.sub(r" +" + _CQ, _CQ, t)
    t = re.sub(r"(?<=[^\s(\[" + _OQ + r"])" + _OQ, " " + _OQ, t)
    t = re.sub(_CQ + r"(?=[A-Za-z0-9])", _CQ + " ", t)
    t = t.replace(_OQ, '"').replace(_CQ, '"')
    t = re.sub(r" {2,}", " ", t)
    return t.strip(" \t")


# ── Capitalization ───────────────────────────────────────────────────────────

_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "approx.", "mr.", "mrs.", "ms.", "dr.", "st.", "no.")
_I_RE = re.compile(r"(?<![\w'’.-])i(?=(?:['’](?:m|ll|ve|d))?(?![\w'’-])(?!\.\w))")


def _cap_word_at(t: str, i: int) -> str:
    """Capitalize the word starting at i if it is plain lowercase."""
    j = i
    while j < len(t) and not t[j].isspace():
        j += 1
    token = t[i:j].rstrip(_PUNCT_CHARS + "\"')]")
    if not token or not token[0].isalpha() or not token[0].islower():
        return t
    if any(c.isupper() or c.isdigit() for c in token) or any(c in token for c in "./_@\\:"):
        return t
    return t[:i] + t[i].upper() + t[i + 1:]


def _capitalize(text: str) -> str:
    t = _I_RE.sub("I", text)
    starts: list[int] = []
    m = re.match(r"[\s\"'(\[]*", t)
    if m:
        starts.append(m.end())
    for m in re.finditer(r"(?:[.!?]+[\"')\]]*[ ]+|\n+)[\"'(\[]*", t):
        punct_start = m.start()
        if t[punct_start] == ".":
            # skip ellipses and abbreviations
            if m.group(0).startswith(".."):
                continue
            word_start = punct_start
            while word_start > 0 and not t[word_start - 1].isspace():
                word_start -= 1
            if t[word_start:punct_start + 1].lower() in _ABBREVIATIONS:
                continue
        starts.append(m.end())
    for i in starts:
        if i < len(t):
            t = _cap_word_at(t, i)
    return t


# ── Public API ───────────────────────────────────────────────────────────────

def process(text: str, cfg: "Config") -> str:
    """Apply fillers, voice commands, replacements, cleanup, capitalization and the trailing space."""
    if not text or not text.strip():
        return ""
    t = text.strip()
    if getattr(cfg, "remove_fillers", True):
        t = _remove_fillers(t)
    if getattr(cfg, "voice_commands", True):
        t = _apply_commands(t)
    t = _apply_replacements(t, getattr(cfg, "replacements", None) or {})
    t = _cleanup(t)
    if not t.strip():
        return ""
    if getattr(cfg, "auto_capitalize", True):
        t = _capitalize(t)
    if getattr(cfg, "trailing_space", True) and not t.endswith("\n"):
        t += " "
    return t


PROMPT_MAX_CHARS = 200


def build_initial_prompt(cfg: "Config") -> str | None:
    """Vocabulary as a short Whisper prompt, e.g. ``"Vocabulary: Kubernetes, PyTorch."``"""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in getattr(cfg, "vocabulary", None) or []:
        term = " ".join(str(raw).split()).strip(" ,;")
        if term and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    if not terms:
        return None
    prefix = "Vocabulary: "
    out: list[str] = []
    length = len(prefix) + 1  # final "."
    for term in terms:
        add = len(term) + (2 if out else 0)
        if length + add > PROMPT_MAX_CHARS:
            break
        out.append(term)
        length += add
    if not out:  # one huge term: truncate it
        return (prefix + terms[0])[: PROMPT_MAX_CHARS - 1].rstrip() + "."
    return prefix + ", ".join(out) + "."
