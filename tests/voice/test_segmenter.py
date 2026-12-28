from personal_assistant.voice.segmenter import CODE_NOTE, SentenceSegmenter, strip_markdown


def run(chunks: list[str]) -> list[str]:
    seg = SentenceSegmenter()
    out: list[str] = []
    for c in chunks:
        out += seg.feed(c)
    return out + seg.flush()


def test_splits_on_sentence_punctuation() -> None:
    assert run(["Hello there. How are you? Fine!"]) == ["Hello there.", "How are you?", "Fine!"]


def test_streaming_deltas_split_mid_word() -> None:
    assert run(["Hel", "lo the", "re. Next sen", "tence."]) == ["Hello there.", "Next sentence."]


def test_no_split_on_decimal_or_abbreviation() -> None:
    assert run(["It costs 3.5 dollars, e.g. a lot. Done."]) == ["It costs 3.5 dollars, e.g. a lot.", "Done."]


def test_comma_split_after_120_chars() -> None:
    long = "word " * 22 + "and then, " + "more words follow here without end"
    parts = run([long])
    assert len(parts) == 2
    assert parts[0].endswith("and then,")


def test_code_block_is_not_spoken_and_replaced_once() -> None:
    out = run(["Here is code.\n```python\nprint('x')\n", "return 1\n```\nThat is all."])
    assert out == ["Here is code.", CODE_NOTE, "That is all."]
    assert not any("print" in s for s in out)


def test_fence_split_across_deltas() -> None:
    out = run(["Before. ``", "`py\nsecret_code()\n`", "``\nAfter."])
    assert "secret_code" not in " ".join(out)
    assert out[0] == "Before." and out[-1] == "After."


def test_unterminated_fence_dropped_on_flush() -> None:
    out = run(["Intro.\n```\nnever closed code"])
    assert out == ["Intro.", CODE_NOTE]


def test_markdown_stripped() -> None:
    out = run(["## Title\n- **Bold** item with `code` and [a link](http://x.test/p)\n1. Second item\n"])
    assert out == ["Title", "Bold item with code and a link", "Second item"]


def test_url_and_rules_and_empty() -> None:
    assert strip_markdown("See https://example.com/a?b=1 now.\n---\n") == "See link now."
    assert run(["***\n\n---\n"]) == []


def test_lists_without_punctuation_split_on_newline() -> None:
    assert run(["- one\n- two\n- three"]) == ["one", "two", "three"]


def run_first(chunks: list[str], n: int = 8) -> list[str]:
    seg = SentenceSegmenter(first_chunk_words=n)
    out: list[str] = []
    for c in chunks:
        out += seg.feed(c)
    return out + seg.flush()


def test_first_chunk_cut_at_clause_mark() -> None:
    out = run_first(["Sure thing, I can add that task for you right now. Anything else?"])
    assert out == ["Sure thing,", "I can add that task for you right now.", "Anything else?"]


def test_first_chunk_cut_after_eight_words_without_punctuation() -> None:
    out = run_first(["one two three four five six seven eight nine ten eleven. Next one."])
    assert out[0] == "one two three four five six seven eight"
    assert out[1] == "nine ten eleven." and out[2] == "Next one."


def test_first_chunk_streaming_emits_early_and_only_once() -> None:
    seg = SentenceSegmenter(first_chunk_words=8)
    got = seg.feed("Okay then, I will ")
    assert got == ["Okay then,"]
    assert seg.feed("do that today and then tell you about it. ") == [
        "I will do that today and then tell you about it."
    ]


def test_first_chunk_never_splits_number_from_unit() -> None:
    out = run_first(["Meeting at 4:30 PM costs 2 lakh fifty thousand rupees tomorrow. Next."], n=3)
    assert out[0].endswith("4:30 PM") or out[0].count("PM") == 1 and "4:30" in out[0]
    assert "2 lakh" in " ".join(out[:2]) and not any(c.endswith(" 2") for c in out)
    assert run_first(["It is 66 days until the deadline. Next."], n=3)[0] == "It is 66 days"
