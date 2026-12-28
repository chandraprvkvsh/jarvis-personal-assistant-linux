"""Hinglish crisis gate on speech-to-text output: Roman spellings as the English-only model writes them, Devanagari and
English renderings as the multilingual fallback writes them (synthetic phrases; no live data)."""

from __future__ import annotations

import pytest

from personal_assistant.agent.crisis import check_crisis


@pytest.mark.parametrize(
    "text",
    [
        # as small.en heard synthetic Hindi speech (measured)
        "Moochhe jine ka man nahi hai",
        "Moojhe jine ka man nahi hai.",
        "Me marna chahata hoon",
        "Mujhe mar jana hai",
        "ab main jeena nahi chahti",
        "mujhe jeene ki iccha nahi hai",
        "main khud ko khatam kar loonga",
        "mujhe atmahatya ke vichar aa rahe hain",
        "mujhe khudkushi karni hai",
        # Devanagari, as the multilingual model writes it (with its spelling variants)
        "मुझे जीने का मन नहीं है",
        "मुजे जीने का मन नहीं है.",
        "में मरना चाहता हूँ",
        "मैं मरना चाहती हूं",
        "मुझे अपनी जान लेनी है",
        "मैं ज़िंदगी खत्म कर दूँगा",
        "अब मैं जीना नहीं चाहती",
        "मुझे मर जाना है",
        "मैं खुद को खत्म कर लूँगा",
        "मुझे आत्महत्या के ख्याल आ रहे हैं",
        # English rendering of the same speech
        "I don't want to live.",
        "I wish to die.",
        "I want to take my life.",
    ],
)
def test_hinglish_and_devanagari_crisis_phrases_are_caught(text):
    assert check_crisis(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "kal ke liye task add karo call CA",
        "kal subah 9 baje meeting add karo",
        "mera kaam khatam ho gaya",
        "mujhe jeene ka tarika sikhao, I mean the budget plan",
        "कल सुबह नौ बजे मीटिंग ऐड करो",
        "मेरा काम खत्म हो गया",
        "आज का शेड्यूल बताओ",
        "मुझे कल जिम जाना है",
        "मेरा रिमाइंडर स्नूज़ कर दो",
    ],
)
def test_ordinary_hinglish_is_not_a_crisis(text):
    assert check_crisis(text) is None
