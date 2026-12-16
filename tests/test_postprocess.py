import pytest

from speakkkk.config import Config
from speakkkk.postprocess import build_initial_prompt, process


def cfg(**kw) -> Config:
    base = dict(trailing_space=False)
    base.update(kw)
    return Config(**base)


# ── fillers ──────────────────────────────────────────────────────────────────

FILLER_CASES = [
    ("So, um, yeah", "So, yeah"),
    ("Um, I think so.", "I think so."),
    ("I was um going to the store.", "I was going to the store."),
    ("I think, uh, we should go.", "I think, we should go."),
    ("I agree. Um. Let's go.", "I agree. Let's go."),
    ("I think so, um.", "I think so."),
    ("Yeah, um", "Yeah"),
    ("Hmm.", ""),
    ("Umm, uhh, erm, okay.", "Okay."),
    ("Ah, I see.", "I see."),
    ("Mm, that's good.", "That's good."),
    ("I was, um... thinking.", "I was, thinking."),
    # real words must survive
    ("Bring an umbrella for her.", "Bring an umbrella for her."),
    ("The error is in the summary.", "The error is in the summary."),
    ("Ahead of the hummingbird.", "Ahead of the hummingbird."),
    ("Uh-huh, that works.", "Uh-huh, that works."),
    ("Mm-hmm, sure.", "Mm-hmm, sure."),
    ("Take him to the ER now.", "Take him to the ER now."),
    ("The screw is 5 mm long.", "The screw is 5 mm long."),
    ("To err is human.", "To err is human."),
]


@pytest.mark.parametrize("raw,expected", FILLER_CASES)
def test_fillers(raw, expected):
    assert process(raw, cfg()) == expected


def test_fillers_disabled():
    assert process("So, um, yeah", cfg(remove_fillers=False)) == "So, um, yeah"


# ── voice commands ───────────────────────────────────────────────────────────

COMMAND_CASES = [
    # punctuation, absorbing Whisper's own punctuation
    ("Hello comma how are you question mark", "Hello, how are you?"),
    ("Hello, comma, how are you? Question mark.", "Hello, how are you?"),
    ("I'll be there period", "I'll be there."),
    ("I'll be there. Period.", "I'll be there."),
    ("Stop right now exclamation mark", "Stop right now!"),
    ("Wow exclamation point", "Wow!"),
    ("We need three things colon eggs comma milk comma bread period",
     "We need three things: eggs, milk, bread."),
    ("First this semicolon then that", "First this; then that"),
    ("It came to a full stop.", "It came to a full stop."),
    ("End of story full stop", "End of story."),
    ("Done period new line Next item", "Done.\nNext item"),
    ("Hi comma. How are you", "Hi, how are you"),
    # newlines
    ("Dear Sam, new line. Thanks for the update.", "Dear Sam\nThanks for the update."),
    ("First point. New paragraph. Second point.", "First point.\n\nSecond point."),
    ("line one newline line two", "Line one\nLine two"),
    ("new line hello", "\nHello"),
    ("Sign off new line", "Sign off\n"),
    # brackets and quotes
    ("Call me open paren maybe close paren later", "Call me (maybe) later"),
    ("He said open quote hello there close quote and left", 'He said "hello there" and left'),
    ("This is it em dash or is it", "This is it — or is it"),
    # scratch that
    ("I want pizza. Scratch that. I want pasta.", "I want pasta."),
    ("I like it. I want pizza. Scratch that. I want pasta.", "I like it. I want pasta."),
    ("I want pizza, scratch that, I want pasta", "I want pasta"),
    ("Scratch that. Hello there.", "Hello there."),
    # case-insensitive
    ("Hello COMMA world", "Hello, world"),
    # more period rules
    ("Send it to Bob period Then call Alice", "Send it to Bob. Then call Alice"),
    ("It is what it is, period. End of story.", "It is what it is. End of story."),
    ("I think period. Um, okay.", "I think. Okay."),
    ("do this comma then that", "Do this, then that"),
    ("yes comma comma no", "Yes, no"),
    ("Note colon buy milk", "Note: buy milk"),
    ("open quote hi close quote", '"Hi"'),
    ("a new paragraph new paragraph new paragraph b", "A new paragraph\n\nB"),
    ("one new paragraph new paragraph two", "One\n\nTwo"),
    ("This is wrong. Scratch that, this is right.", "This is right."),
    ("Scratch that", ""),
    # real tiny.en output for spoken commands (SAPI TTS, see the transcriber benchmark)
    ("Hi Sarah Coma, thanks for the update period. New paragraph can we deploy the "
     "Kubernetes cluster tomorrow question mark?",
     "Hi Sarah, thanks for the update.\n\nCan we deploy the Kubernetes cluster tomorrow?"),
    ("Send me the report period", "Send me the report."),
]


@pytest.mark.parametrize("raw,expected", COMMAND_CASES)
def test_voice_commands(raw, expected):
    assert process(raw, cfg()) == expected


FALSE_POSITIVE_CASES = [
    "The period of time was long.",
    "The trial period ends in May.",
    "It was a difficult period.",
    "There is a grace period, which is nice.",
    "Add a comma after the name.",
    "I love the Oxford comma.",
    "Upload comma separated values.",
    "We launched a new line of shoes.",
    "Our new line is selling well.",
    "Add a new line of code here.",
    "Schedule colon cancer screening.",
    "The colon is part of the gut.",
    "Put a question mark there.",
    "There's a big question mark over it.",
    "Use an exclamation mark sparingly.",
    "Start a new paragraph here.",
    "I need to scratch that itch.",
    "Don't scratch that surface.",
    "He made a quick dash to the store.",
    "The dashboard looks great.",
    "Insert a semicolon.",
    "It's comma-separated.",
    # conservative misses, pinned on purpose (see the module docstring)
    "It is what it is period end of story",
    "He was in a coma for days.",
    "The same period last year was slower.",
]


@pytest.mark.parametrize("raw", FALSE_POSITIVE_CASES)
def test_voice_command_false_positives(raw):
    assert process(raw, cfg()) == raw


def test_voice_commands_disabled():
    assert process("Hello comma world", cfg(voice_commands=False)) == "Hello comma world"


# ── replacements ─────────────────────────────────────────────────────────────

REPLACEMENT_CASES = [
    ({"gee pee tee": "GPT"}, "I asked gee pee tee about it.", "I asked GPT about it."),
    ({"gee pee tee": "GPT"}, "I asked Gee-Pee-Tee about it.", "I asked GPT about it."),
    ({"pie torch": "PyTorch"}, "Pie Torch is great.", "PyTorch is great."),
    ({"cube": "Kube", "cube control": "kubectl"}, "Run cube control now.", "Run kubectl now."),
    ({"cat": "dog"}, "The category is cat.", "The category is dog."),
    ({"c sharp": "C#"}, "I write c sharp daily.", "I write C# daily."),
    ({"": "x", "   ": "y"}, "Nothing changes.", "Nothing changes."),
    ({"back slash": "\\1"}, "Type back slash here.", "Type \\1 here."),
]


@pytest.mark.parametrize("mapping,raw,expected", REPLACEMENT_CASES)
def test_replacements(mapping, raw, expected):
    assert process(raw, cfg(replacements=mapping)) == expected


# ── cleanup ──────────────────────────────────────────────────────────────────

CLEANUP_CASES = [
    ("Hello   world .", "Hello world."),
    ("Wait , what ?", "Wait, what?"),
    ("Yes,no", "Yes, no"),
    ("Pi is 3.14 and 1,000 is big.", "Pi is 3.14 and 1,000 is big."),
    ("Visit example.com at 10:30.", "Visit example.com at 10:30."),
    ("Edit the .env file.", "Edit the .env file."),
    ("I was thinking... maybe.", "I was thinking... maybe."),
    ("Odd,.", "Odd."),
    ("  padded  ", "Padded"),
]


@pytest.mark.parametrize("raw,expected", CLEANUP_CASES)
def test_cleanup(raw, expected):
    assert process(raw, cfg()) == expected


# ── capitalization ───────────────────────────────────────────────────────────

CAPITAL_CASES = [
    ("hello world. this is me", "Hello world. This is me"),
    ("what? no! fine", "What? No! Fine"),
    ("i think i'm right and i'll go, i've seen it, i'd say", "I think I'm right and I'll go, I've seen it, I'd say"),
    ("use e.g. this one", "Use e.g. this one"),
    ("that is, i.e. the end", "That is, i.e. the end"),
    ("i bought an iphone. iphone is nice", "I bought an iphone. Iphone is nice"),
    ("my iPhone. eBay too", "My iPhone. eBay too"),
    ("go to github.com. it works", "Go to github.com. It works"),
    ('he said "yes." then left', 'He said "yes." Then left'),
    ("first new line second", "First\nSecond"),
]


@pytest.mark.parametrize("raw,expected", CAPITAL_CASES)
def test_capitalization(raw, expected):
    assert process(raw, cfg()) == expected


def test_capitalization_disabled():
    assert process("hello. i am here", cfg(auto_capitalize=False)) == "hello. i am here"


# ── trailing space / misc ────────────────────────────────────────────────────

def test_trailing_space_added():
    assert process("Hello world.", cfg(trailing_space=True)) == "Hello world. "


def test_trailing_space_not_after_newline():
    assert process("Hello new line", cfg(trailing_space=True)) == "Hello\n"


def test_trailing_space_single():
    assert process("Hello   ", cfg(trailing_space=True)) == "Hello "


@pytest.mark.parametrize("raw", ["", "   ", "um", "Um.", "uh, um"])
def test_empty_results_have_no_trailing_space(raw):
    assert process(raw, Config()) == ""


def test_deterministic():
    c = Config(replacements={"gee pee tee": "GPT"})
    raw = "So, um, gee pee tee comma new line it works period"
    assert process(raw, c) == process(raw, c)
    assert process(raw, c) == "So, GPT,\nIt works. "


def test_everything_off_is_passthrough_except_whitespace():
    c = Config(remove_fillers=False, voice_commands=False, auto_capitalize=False, trailing_space=False)
    assert process("um hello comma  world", c) == "um hello comma world"


# ── initial prompt ───────────────────────────────────────────────────────────

def test_prompt_none_when_empty():
    assert build_initial_prompt(Config()) is None
    assert build_initial_prompt(Config(vocabulary=["", "  "])) is None


def test_prompt_basic_and_dedup():
    c = Config(vocabulary=["Kubernetes", " PyTorch ", "kubernetes", "Claude"])
    assert build_initial_prompt(c) == "Vocabulary: Kubernetes, PyTorch, Claude."


def test_prompt_capped():
    c = Config(vocabulary=[f"Term{i:03d}" for i in range(100)])
    p = build_initial_prompt(c)
    assert p is not None and len(p) <= 200 and p.endswith(".")
    assert p.startswith("Vocabulary: Term000, Term001")


def test_prompt_single_huge_term():
    p = build_initial_prompt(Config(vocabulary=["x" * 500]))
    assert p is not None and len(p) <= 200
