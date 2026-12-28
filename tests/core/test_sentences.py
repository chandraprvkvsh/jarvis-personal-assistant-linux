# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""One sentence splitter for the spoken cap, the approval read-back and the answer checks.

Before: each caller split at every ". " (search eval, held-out 58: "Aug. 23, 2023" came out as "Aug [6]. 23, 2023"),
and the voice segmenter skipped a boundary when the text merely ENDED in the letters of an abbreviation ("the best.",
"three items.", "the piano." were never sentence ends)."""

from __future__ import annotations

import time

import pytest

from personal_assistant import sentences
from personal_assistant.agent import websearch as ws
from personal_assistant.tools import wellbeing as wb
from personal_assistant.voice.segmenter import SentenceSegmenter
from personal_assistant.voice.session import split_readback
from personal_assistant.voice.speak.normalise import TrustedText
from personal_assistant.voice.speak.short import shorten

# (text, the sentences it must give)
TABLE: list[tuple[str, list[str]]] = [
    # ---- months and weekdays
    ("It landed on Aug. 23, 2023. India cheered.", ["It landed on Aug. 23, 2023.", "India cheered."]),
    ("Due 5 Jan. 2027 at noon. Pay early.", ["Due 5 Jan. 2027 at noon.", "Pay early."]),
    (
        "The filing is due in Sept. and not before. Plan for it.",
        ["The filing is due in Sept. and not before.", "Plan for it."],
    ),
    ("Filed on Dec. 31. Then closed.", ["Filed on Dec. 31.", "Then closed."]),
    ("We meet on Sat. 5 Dec. at ten. Bring the deck.", ["We meet on Sat. 5 Dec. at ten.", "Bring the deck."]),
    ("It happened in Aug. The launch slipped.", ["It happened in Aug.", "The launch slipped."]),
    ("Oct. 2 is a holiday. Banks close.", ["Oct. 2 is a holiday.", "Banks close."]),
    ("Thu. evening works. Shall I book it?", ["Thu. evening works.", "Shall I book it?"]),
    ("I sat. Then I stood.", ["I sat.", "Then I stood."]),
    ("Sun. 3 Jan. is free. Rest then.", ["Sun. 3 Jan. is free.", "Rest then."]),
    # ---- titles
    ("Call Dr. Rao at five. He is free.", ["Call Dr. Rao at five.", "He is free."]),
    ("Mr. and Mrs. Iyer came. They left early.", ["Mr. and Mrs. Iyer came.", "They left early."]),
    ("Ask Prof. Mehta. She knows.", ["Ask Prof. Mehta.", "She knows."]),
    (
        "Smt. Sharma and Shri. Verma signed. It is done.",
        ["Smt. Sharma and Shri. Verma signed.", "It is done."],
    ),
    ("Ms. Khan will call. Wait for her.", ["Ms. Khan will call.", "Wait for her."]),
    ("dr. rao is in. Call now.", ["dr. rao is in.", "Call now."]),
    ("Dr. The Great is a film. I liked it.", ["Dr. The Great is a film.", "I liked it."]),
    ("Send it to Capt. Singh. He flies today.", ["Send it to Capt. Singh.", "He flies today."]),
    ("I met Jr. engineers there. They were kind.", ["I met Jr. engineers there.", "They were kind."]),
    # ---- e.g., i.e., etc., vs.
    ("Use a tool, e.g. Python or Go. It helps.", ["Use a tool, e.g. Python or Go.", "It helps."]),
    ("Pick one, i.e. the first. Then stop.", ["Pick one, i.e. the first.", "Then stop."]),
    ("Buy rice, dal, etc. Then cook.", ["Buy rice, dal, etc.", "Then cook."]),
    ("Buy rice, dal, etc. and cook.", ["Buy rice, dal, etc. and cook."]),
    ("Buy rice, dal, etc. Asha will cook.", ["Buy rice, dal, etc.", "Asha will cook."]),
    ("India vs. Australia starts at nine. Watch it.", ["India vs. Australia starts at nine.", "Watch it."]),
    ("(e.g. a walk) helps. Try it.", ["(e.g. a walk) helps.", "Try it."]),
    ("It is approx. 40 km away. Leave early.", ["It is approx. 40 km away.", "Leave early."]),
    ("See fig. 3 for the trend. It rises.", ["See fig. 3 for the trend.", "It rises."]),
    ("I ate a fig. It was sweet.", ["I ate a fig.", "It was sweet."]),
    # ---- U.S., U.K., a.m., p.m., degrees
    ("The U.S. market opens late. Plan around it.", ["The U.S. market opens late.", "Plan around it."]),
    ("She moved to the U.S. She likes it.", ["She moved to the U.S.", "She likes it."]),
    ("The U.K. and the U.S. agreed. That helps.", ["The U.K. and the U.S. agreed.", "That helps."]),
    ("The U.S. President spoke. Markets fell.", ["The U.S. President spoke.", "Markets fell."]),
    ("Call at 5 p.m. tomorrow. I will remind you.", ["Call at 5 p.m. tomorrow.", "I will remind you."]),
    ("The call is at 5 p.m. I will remind you.", ["The call is at 5 p.m.", "I will remind you."]),
    ("The call is at 5 p.m. Asha joins.", ["The call is at 5 p.m.", "Asha joins."]),
    ("It starts at 9 a.m. IST on Monday. Be early.", ["It starts at 9 a.m. IST on Monday.", "Be early."]),
    ("It starts at 9 a.m. Monday. Be early.", ["It starts at 9 a.m. Monday.", "Be early."]),
    ("She has a Ph.D. in physics. She teaches.", ["She has a Ph.D. in physics.", "She teaches."]),
    ("He did his B.Tech. at IIT. Then an MBA.", ["He did his B.Tech. at IIT.", "Then an MBA."]),
    # ---- No. 5, Sr. No., list numbers
    ("Take bus No. 5 from the gate. It is quick.", ["Take bus No. 5 from the gate.", "It is quick."]),
    ("Flat no. 12 is ours. Ring twice.", ["Flat no. 12 is ours.", "Ring twice."]),
    ("I said no. Then I left.", ["I said no.", "Then I left."]),
    ("No. I will not go.", ["No.", "I will not go."]),
    ("See Sr. No. 4 in the sheet. It is wrong.", ["See Sr. No. 4 in the sheet.", "It is wrong."]),
    ("See pp. 12 to 14. They cover it.", ["See pp. 12 to 14.", "They cover it."]),
    ("1. Buy milk", ["1. Buy milk"]),
    ("Steps:\n2. Call the bank. Then wait.", ["Steps:\n2. Call the bank.", "Then wait."]),
    ("We shipped in 2023. Then we grew.", ["We shipped in 2023.", "Then we grew."]),
    ("Use Python 3. It is stable.", ["Use Python 3.", "It is stable."]),
    # ---- decimals and versions
    ("Pi is 3.14 roughly. Use it.", ["Pi is 3.14 roughly.", "Use it."]),
    ("It costs 3.5 dollars. Done.", ["It costs 3.5 dollars.", "Done."]),
    ("The release is 26.15.1 today. Update soon.", ["The release is 26.15.1 today.", "Update soon."]),
    ("Growth was 0.5 percent. That is low.", ["Growth was 0.5 percent.", "That is low."]),
    ("Version v2.0 is out. Try it.", ["Version v2.0 is out.", "Try it."]),
    ("It rose by .5 points. Fine.", ["It rose by .5 points.", "Fine."]),
    # ---- URLs, domains, files, email
    (
        "Read https://nodejs.org/en/about for more. It is short.",
        ["Read https://nodejs.org/en/about for more.", "It is short."],
    ),
    (
        "The site is https://nodejs.org. It is official.",
        ["The site is https://nodejs.org.", "It is official."],
    ),
    (
        "According to rbi.org.in, the rate held. Good news.",
        ["According to rbi.org.in, the rate held.", "Good news."],
    ),
    (
        "Open www.example.com/a.b?x=1.2 now. Then log in.",
        ["Open www.example.com/a.b?x=1.2 now.", "Then log in."],
    ),
    ("Edit main.py. Then run it.", ["Edit main.py.", "Then run it."]),
    ("Mail asha@example.com. She will reply.", ["Mail asha@example.com.", "She will reply."]),
    # ---- Rs. and Indian number formats
    ("It costs Rs. 500 a month. Pay now.", ["It costs Rs. 500 a month.", "Pay now."]),
    ("The fee is Rs. 1,50,000 a year. Budget for it.", ["The fee is Rs. 1,50,000 a year.", "Budget for it."]),
    ("Pay Rs.2,500 today. Keep the receipt.", ["Pay Rs.2,500 today.", "Keep the receipt."]),
    ("The round is ₹2.5 crore. It closes soon.", ["The round is ₹2.5 crore.", "It closes soon."]),
    (
        "Revenue was 12,34,567.50 rupees. Costs were lower.",
        ["Revenue was 12,34,567.50 rupees.", "Costs were lower."],
    ),
    ("He owes Rs. ₹5,000 still. Remind him.", ["He owes Rs. ₹5,000 still.", "Remind him."]),
    ("You hold 1.5 lakh in cash. Keep it.", ["You hold 1.5 lakh in cash.", "Keep it."]),
    ("The cap is 10 lakh. It is firm.", ["The cap is 10 lakh.", "It is firm."]),
    ("Acme Pvt. Ltd. is the vendor. Pay them.", ["Acme Pvt. Ltd. is the vendor.", "Pay them."]),
    ("The vendor is Acme Pvt. Ltd. They are slow.", ["The vendor is Acme Pvt. Ltd.", "They are slow."]),
    (
        "Infosys Ltd. and Wipro Ltd. replied. Both agreed.",
        ["Infosys Ltd. and Wipro Ltd. replied.", "Both agreed."],
    ),
    # ---- initials
    ("J. K. Rowling wrote it. I read it.", ["J. K. Rowling wrote it.", "I read it."]),
    ("Ask A. P. Singh. He knows.", ["Ask A. P. Singh.", "He knows."]),
    ("We chose plan B. Then we shipped.", ["We chose plan B.", "Then we shipped."]),
    ("So do I. Asha agrees.", ["So do I.", "Asha agrees."]),
    # ---- words that only END like an abbreviation (the old voice segmenter never split these)
    ("That was the best. Now rest.", ["That was the best.", "Now rest."]),
    ("You have three items. Start with one.", ["You have three items.", "Start with one."]),
    ("She plays the piano. He sings.", ["She plays the piano.", "He sings."]),
    ("Do this first. Then that.", ["Do this first.", "Then that."]),
    ("Check the alarms. Sleep well.", ["Check the alarms.", "Sleep well."]),
    # ---- other terminators, quotes, Hinglish
    ("Really? Yes! Good.", ["Really?", "Yes!", "Good."]),
    ("Kal subah 9 baje call hai. Yaad rakhna.", ["Kal subah 9 baje call hai.", "Yaad rakhna."]),
    ("Wait... Then go. Fine.", ["Wait...", "Then go.", "Fine."]),
    ("One sentence only", ["One sentence only"]),
]


def test_the_table_is_big_enough():
    assert len(TABLE) >= 60 and len({t for t, _ in TABLE}) == len(TABLE)


@pytest.mark.parametrize(("text", "want"), TABLE, ids=[t[:40] for t, _ in TABLE])
def test_split_sentences(text, want):
    assert sentences.split_sentences(text) == want


def _segment(text: str, step: int | None = None) -> list[str]:
    seg = SentenceSegmenter()
    out: list[str] = []
    for i in range(0, len(text), step or len(text)):
        out += seg.feed(text[i : i + (step or len(text))])
    return out + seg.flush()


# the voice segmenter also cuts at newlines and strips list numbers: those rows are checked in their own tests below
SEG = [(t, w) for t, w in TABLE if "\n" not in t and "http" not in t and not t[:1].isdigit() and len(t) < 110]


@pytest.mark.parametrize(("text", "want"), SEG, ids=[t[:40] for t, _ in SEG])
@pytest.mark.parametrize("step", [None, 1, 7])
def test_voice_segmenter_gives_the_same_sentences_however_the_text_arrives(text, want, step):
    assert _segment(text, step) == want


def test_voice_segmenter_keeps_a_list_number_with_its_line():
    # before: "1." was a sentence of its own, spoken and counted against the three-sentence cap
    assert _segment("1. Buy milk\n2. Call Dr. Rao at 5 p.m. today\n") == [
        "Buy milk",
        "Call Dr. Rao at 5 p.m. today",
    ]


def test_spoken_cap_counts_whole_sentences():
    text = (
        "Chandrayaan-3 landed on Aug. 23, 2023. Dr. Somanath led ISRO then. The budget was approx. Rs. 615 crore. "
        "It was a first. More followed."
    )
    spoken, trimmed = shorten(text)
    assert trimmed is True
    assert spoken == (
        "Chandrayaan-3 landed on Aug. 23, 2023. Dr. Somanath led ISRO then. The budget was approx. Rs. 615 crore. "
        "There's more on screen."
    )
    assert shorten("That was the best. Now rest. Sleep by ten. Wake at six.")[0].startswith(
        "That was the best. Now rest. Sleep by ten."
    )


def test_readback_is_not_cut_after_a_title_or_a_time():
    parts = split_readback(
        TrustedText(
            "Remind you to call Dr. Rao at 5 p.m. Monday about the U.S. Visa form. To approve, say confirm, "
            "followed by the code: maple tiger."
        )
    )
    assert parts[-1] == "To approve, say confirm, followed by the code: maple tiger."
    assert " ".join(parts).startswith("Remind you to call Dr. Rao at 5 p.m. Monday about the U.S. Visa form.")
    assert not any(p.rstrip().endswith(("Dr.", "p.m.")) for p in parts)  # before: "... call Dr." was a chunk
    assert all(isinstance(p, TrustedText) for p in parts)


def test_wellbeing_spoken_answer_keeps_a_date_whole():
    s = wb.spoken(
        "Sleep debt builds up. A study from Aug. 2023 by Dr. Walker says so. Rest helps. More here.", []
    )
    assert "Aug. 2023 by Dr. Walker says so." in s


def test_search_answer_keeps_the_date_and_its_citation_together():
    # held-out 58: the lead sentence was split at "Aug." and the citation lent to the first half: "Aug [6]. 23, 2023"
    items = [
        ws.WebResult(
            title="Chandrayaan-3",
            url="https://isro.example/c3",
            snippet="Chandrayaan-3 landed near the lunar south pole on Aug. 23, 2023, a first for India.",
            domain="isro.example",
        )
    ]
    out, _flags = ws.ground(
        "Chandrayaan-3 landed near the lunar south pole on Aug. 23, 2023. "
        "According to isro.example, it was a first for India [1].",
        items,
        "chandrayaan 3 kab land hua",
        "Wednesday 2026-12-23 10:00",
    )
    assert "Aug [" not in out and "Aug. 23, 2023" in out


def test_long_input_is_linear():
    text = ("1. " * 20000) + ("Dr. " * 20000) + ("x" * 50000) + ". " + ("a.b. " * 20000)
    t0 = time.perf_counter()
    sentences.split_sentences(text)
    _segment(text[:60000])
    assert time.perf_counter() - t0 < 5.0
