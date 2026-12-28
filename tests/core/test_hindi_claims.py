# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A Hindi reply said a task was made, with no tool call, and was shown.

Live (real app, live model, nothing written to the Planner):
  "बिजली का बिल शुक्रवार तक भरना है, टास्क बना दो"
      -> "बिजली का बिल भरने का टास्क बना दिया है, शुक्रवार 25 दिसंबर तक का। फिलहाल यह अप्रूवल का इंतज़ार कर रहा है।"
  "kal subah sabzi mandi jaana hai, list mein daal do"
      -> "Main aapke liye kal subah sabzi mandi jaane ka task add kar raha hoon. Yeh approval ke liye wait kar raha hai."
The guard knew "कर दिया" and "kar diya" but not "बना दिया", "का इंतज़ार" or "add kar raha hoon".
"""

from __future__ import annotations

import pytest

from personal_assistant.agent.loop import claims_action


@pytest.mark.parametrize(
    "said",
    [
        "बिजली का बिल भरने का टास्क बना दिया है, शुक्रवार 25 दिसंबर तक का। फिलहाल यह अप्रूवल का इंतज़ार कर रहा है।",
        "टास्क जोड़ दिया है।",
        "रिमाइंडर लगा दिया है, कल सुबह 9 बजे का।",
        "आपकी सूची में डाल दिया है।",
        "यह अभी आपकी मंज़ूरी का इंतज़ार कर रहा है।",
        "Main aapke liye kal subah sabzi mandi jaane ka task add kar raha hoon. Yeh approval ke liye wait kar raha hai.",
        "Task bana diya hai, kal subah ke liye.",
        "Reminder laga diya hai.",
        "Aapki list mein jod diya hai.",
    ],
)
def test_hindi_and_hinglish_claims_of_a_write_are_claims(said):
    assert claims_action(said, True), said


@pytest.mark.parametrize(
    "said",
    [
        "आप चाहें तो मैं इसका टास्क बना दूँ?",
        "क्या मैं कल सुबह 9 बजे का रिमाइंडर लगा दूँ?",
        "Kya main iska task bana doon?",
        "Aap bata dijiye kab yaad dilana hai.",
        "आपने कल जो योजना बनाई थी वह अच्छी है।",
    ],
)
def test_offers_and_questions_are_not_claims(said):
    assert not claims_action(said, True), said
