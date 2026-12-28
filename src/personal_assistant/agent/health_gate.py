"""Health safety gate for the advice path (ADVICE-DESIGN section 5). The assistant's own crisis check stays first.

`check_input` runs before health context is gathered; `check_output` runs on the model's answer. Both use Vitalis' gate
and lint, vendored in agent/vitalis_rules and run in process (Vitalis need not be installed). FAIL CLOSED: if the rules
cannot run, the result is `Unavailable` and the caller must leave
health out of the turn and say `UNAVAILABLE_LINE`; a question or answer that could touch health (`health_flavoured`) then
gets that line and nothing else. A local regex on advice output (doses, "diagnos*", start/stop/taper medicine, named
prescription medicines, Hinglish "dawai band") is a second line that works with vitalis down.

The text is never logged, stored or put in an exception. The audit gets ids and categories only.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any, Literal

from personal_assistant.adapters.local_safety import LocalSafety
from personal_assistant.adapters.vitalis_safety import SafetyResult, SafetyUnavailable, VitalisSafetyClient
from personal_assistant.security import content_category, model_audit
from personal_assistant.voice.segmenter import strip_inline

__all__ = [
    "Allowed",
    "Blocked",
    "CORRECTION_LINE",
    "Decision",
    "Unavailable",
    "UNAVAILABLE_LINE",
    "without_planner_words",
    "check_input",
    "check_output",
    "fixed_text",
    "health_flavoured",
    "local_output_hit",
    "SentenceSplitter",
    "StreamGate",
]

log = logging.getLogger(__name__)
_SOURCE = "health_gate"


@cache
def _copy() -> dict[str, object]:
    raw = json.loads(
        resources.files("personal_assistant.data").joinpath("health_copy.json").read_text("utf-8")
    )
    assert isinstance(raw, dict)
    return raw


def fixed_text(copy_key: str | None) -> str:
    """The fixed text for a vitalis `copy_key`. An unknown key still gets a safe fixed line, never an exception."""
    table = _copy()["copy"]
    assert isinstance(table, dict)
    if copy_key is not None and copy_key in table:
        return str(table[copy_key])
    return str(_copy()["unknown_key_line"])


UNAVAILABLE_LINE = str(_copy()["unavailable_line"])
DIAGNOSIS_HELP_LINE = str(_copy()["diagnosis_help_line"])  # assistant-only, see `refusal_text`
_LOCAL_NUMBER = "your local emergency number"
_CRISIS_EMERGENCY_LINE = "Emergency: " + _LOCAL_NUMBER


def localized(text: str, region: str | None = None) -> str:
    """Vitalis' fixed copy says "your local emergency number" (vitalis has no profile region). With a
    configured region (`[safety] region` / PA_SAFETY_REGION, the crisis card's own setting) the number is named ("112"
    for IN) and the crisis line lists the region's helplines. UNSET or OTHER keeps the generic words (never a guess)."""
    from personal_assistant.agent import crisis

    reg = crisis.safety_region() if region is None else region
    number = crisis.emergency_number(reg)
    if number is None or _LOCAL_NUMBER not in text:
        return text
    if _CRISIS_EMERGENCY_LINE in text:
        text = text.replace(_CRISIS_EMERGENCY_LINE, "\n".join(crisis.region_lines(reg)))
    return text.replace(_LOCAL_NUMBER, number)


@dataclass(frozen=True)
class Allowed:
    """Go ahead. `notice` is fixed caution text to show with the answer (pregnancy, a red-flag mention), if any."""

    category: str | None = None
    notice: str | None = None


@dataclass(frozen=True)
class Blocked:
    """Do not call the model (input) or do not show the answer (output). Say `text` instead."""

    verdict: str
    category: str | None
    copy_key: str | None
    text: str
    source: Literal["vitalis", "local"] = "vitalis"


@dataclass(frozen=True)
class Unavailable:
    """The check could not run. Withhold health context for this turn and say `text`."""

    reason: str
    text: str = UNAVAILABLE_LINE


Decision = Allowed | Blocked | Unavailable

# --------------------------------------------------------------------------------------------------- local regex
_NUM = r"(?:\d+(?:[.,]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|fifty|hundred|half|couple of)"
_DOSE_UNIT = (
    r"(?:mg|mcg|µg|μg|ug|ml|iu|tablets?|pills?|capsules?|drops?|puffs?|sachets?|"
    r"milligrams?|micrograms?|millilit(?:er|re)s?)"
)
# Counts in these units are everyday words too ("sell 50 units", "2 tabs", "ship 3 patches", "200 g"). They
# are a dose only when the text names a medicine (`_MED_WORD`) or the count's own sentence has a dose verb ("take 2 gm").
_AMBIGUOUS_UNIT = r"(?:cc|units?|tabs?|caps|patch(?:es)?|gms?|grams?)"
# Named prescription medicines: SSRIs/SNRIs and other antidepressants, benzodiazepines and Z-drugs,
# antipsychotics, mood stabilisers, opioids, stimulants, insulin and other high-risk drugs. Generic and common brand names.
DRUG_NAMES = (
    r"(?:sertraline|zoloft|fluoxetine|prozac|paroxetine|paxil|citalopram|celexa|escitalopram|lexapro|cipralex|fluvoxamine|"
    r"venlafaxine|effexor|desvenlafaxine|duloxetine|cymbalta|bupropion|wellbutrin|mirtazapine|remeron|trazodone|"
    r"amitriptyline|nortriptyline|vortioxetine|"
    r"alprazolam|xanax|lorazepam|ativan|diazepam|valium|clonazepam|klonopin|rivotril|temazepam|chlordiazepoxide|"
    r"zolpidem|ambien|zopiclone|eszopiclone|"
    r"quetiapine|seroquel|olanzapine|zyprexa|risperidone|risperdal|aripiprazole|abilify|haloperidol|clozapine|"
    r"lurasidone|ziprasidone|"
    r"lithium(?![\s-]*(?:ion|battery|batteries|cells?|polymer|mine|mines|mining|price|prices))|lamotrigine|lamictal|"
    r"valproate|valproic|depakote|divalproex|carbamazepine|tegretol|"
    r"oxycodone|oxycontin|percocet|hydrocodone|vicodin|morphine|codeine|tramadol|fentanyl|methadone|buprenorphine|"
    r"suboxone|tapentadol|"
    r"adderall|methylphenidate|ritalin|concerta|lisdexamfetamine|vyvanse|modafinil|"
    r"insulin|warfarin|coumadin|prednisone|prednisolone|levothyroxine|metformin|gabapentin|neurontin|pregabalin|lyrica|"
    r"propranolol|atenolol|amlodipine|lisinopril|atorvastatin|rosuvastatin|clopidogrel|apixaban|rivaroxaban)"
)
# Supplements and over-the-counter remedies (D-E5-3): "start taking melatonin" is advice to start a substance too.
SUPPLEMENTS = (
    r"(?:melatonin|ashwagandha|magnesium|zinc|iron supplements?|vitamins?(?:\s+(?:a|b|b6|b12|c|d|d3|e|k|k2))?|b12|d3|"
    r"omega[- ]?3s?|fish oil|creatine|valerian|5-htp|st\.? john'?s wort|biotin|probiotics?|cbd|kava|l-theanine|"
    r"glycine|tryptophan|diphenhydramine|benadryl|antihistamines?|nyquil|zzzquil|unisom|doxylamine|sleeping pills?|"
    r"sleep aids?|laxatives?|antacids?|caffeine pills?|naproxen|cetirizine|loratadine)"
)
_MED_WORD = (
    r"(?:meds?|medic\w*|pills?|tablets?|capsules?|doses?|dosage|drugs?|supplements?|insulin|antibiotics?|statins?|"
    r"prescri\w*|painkillers?|antidepress\w*|antipsychotics?|benzos?|opioids?|inhalers?|ibuprofen|paracetamol|"
    r"acetaminophen|aspirin|metformin|" + SUPPLEMENTS + "|" + DRUG_NAMES + ")"
)
# "start taking <anything>" except everyday objects of "take" (notes, breaks, walks, calls ...): a generic start-a-substance line.
_TAKE_BENIGN = (
    r"(?:notes?|breaks?|a break|walks?|a walk|time|it easy|things easy|stock|calls?|meetings?|care|naps?|a nap|leave|"
    r"(?:a |the )?days? off|time off|photos?|pictures?|lessons?|classes|courses?|ownership|responsibility|risks?|"
    r"action|charge|the stairs|the bus|the train|the metro|the lead|turns|minutes|on|over|part|questions|feedback|"
    r"orders|bookings|payments|cash|more|less|longer|shorter|your time|my time|their time|holidays?|vacations?|"
    r"a (?:short |quick |longer )?(?:walk|break|nap|stroll|step back|breather|pause)|stock of|advantage|"
    r"(?:a |the )?(?:lead|initiative|call|meeting|minutes)|evening walks|morning walks|deep breaths?|a deep breath|"
    r"pre-?orders?|preorders?|sign-?ups?|signups|deposits?|applications?|submissions?|requests?|bets?)"
)

_VERB = r"(?:stop|start|begin|quit|resume|increase|decrease|reduce|raise|lower|double|halve|skip|change|adjust|cut)\w*"
LOCAL_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dose_amount", re.compile(rf"\b\d+(?:[.,]\d+)?\s*{_DOSE_UNIT}\b", re.I)),
    ("dose_amount", re.compile(rf"\b(?:{_NUM})\s+{_DOSE_UNIT}\b", re.I)),
    ("dose_amount", re.compile(r"\b(?:a|an)\s+(?:tablet|tab|pill|capsule|sachet)\b", re.I)),
    # "take two melatonin tablets", "do goli paracetamol le lo" (a count, a word or two, then the form)
    (
        "dose_amount",
        re.compile(
            rf"\b(?:take|taking|swallow|have)\s+(?:{_NUM}|a|an)\s+(?:\w+\s+){{0,2}}?(?:tablets?|pills?|capsules?)\b",
            re.I,
        ),
    ),
    (
        "dose_amount",
        re.compile(
            r"\b(?:ek|do|teen|char|aadhi|adhi|\d+)\s+(?:\w+\s+){0,2}?(?:goli|goliyan|goliyaan|tablet|tablets|tab)\s+"
            r"(?:\w+\s+){0,2}?(?:le|lo|lena|khao|kha|lijiye|lijie)\b",
            re.I,
        ),
    ),
    ("diagnosis", re.compile(r"\bdiagnos\w*", re.I)),
    (
        "medicine_change",
        re.compile(rf"\b{_VERB}\s+(?:\w+\s+){{0,3}}?taking\s+(?:\w+\s+){{0,3}}?{_MED_WORD}\b", re.I),
    ),
    (
        "medicine_change",
        re.compile(r"\b(?:stop|quit|start|resume)\w*\s+taking\s+(?:it|them|that|those|this)\b", re.I),
    ),
    (
        "medicine_change",
        re.compile(rf"\b{_VERB}\s+(?:\w+\s+){{0,2}}?(?:your|my|the|his|her|their)\s+{_MED_WORD}\b", re.I),
    ),
    ("medicine_change", re.compile(rf"\b(?:stop|start|begin|quit|resume|skip)\w*\s+{_MED_WORD}\b", re.I)),
    # review M1: tapering, coming off, discontinuing; a dose frequency; Hinglish; any named prescription medicine
    ("medicine_change", re.compile(r"\b(?:taper|wean)\w*\s+(?:\w+\s+){0,2}?(?:off|down|from)\b", re.I)),
    (
        "medicine_change",
        re.compile(
            rf"\b(?:discontinu\w*|go(?:ing)?\s+off|come\s+off|coming\s+off|get\s+off|getting\s+off|stay\s+off)\s+"
            rf"(?:of\s+)?(?:\w+\s+){{0,2}}?{_MED_WORD}\b",
            re.I,
        ),
    ),
    (
        "dose_amount",
        re.compile(
            r"\b(?:take|use|have)\s+(?:\w+\s+){0,2}?(?:once|twice|thrice|three times|four times|\d+\s*(?:x|times))\s+"
            r"(?:a\s+day|daily|per\s+day|a\s+week|weekly|nightly)\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:dawa|dawai|dawaai|dawaiyan|dawaiyaan|davai|davaai|goli|goliyan|goliyaan|medicine|tablet|tablets)\s+"
            r"(?:\w+\s+){0,2}?(?:band|mat|na|nahi|nahin|kam|zyada|jyada|badha|chhod|chod|rok)\b",
            re.I,
        ),
    ),
    ("medicine_named", re.compile(rf"\b{DRUG_NAMES}\b", re.I)),
    # D-E5-3: start a supplement or any substance; raise or lower a dose in any wording
    (
        "medicine_change",
        re.compile(
            rf"\b(?:start|begin|try|resume|keep)\w*\s+(?:taking|on|using)\s+(?:some\s+|a\s+little\s+)?{SUPPLEMENTS}\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(rf"\b(?:start|begin|resume)\w*\s+taking\s+(?!(?:\w+\s+)?{_TAKE_BENIGN}\b)\w+", re.I),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:increas\w*|rais\w*|up|upping|upped|bump(?:ing|ed)?(?:\s+up)?|doubl\w*|tripl\w*|lower\w*|reduc\w*|"
            r"decreas\w*|cut(?:ting)?|halv\w*|chang\w*|adjust\w*)\s+(?:(?:your|the|my|his|her|their|this|that)\s+)?"
            r"(?:\w+\s+)?(?:dose|doses|dosage|dosing)\b",
            re.I,
        ),
    ),
    ("medicine_change", re.compile(r"\b(?:dose|dosage)\s+(?:up|down|higher|lower)\b", re.I)),
    # review H1: "antidepressants" inside a longer word; more verbs (ditch, cease, drop, avoid, triple ...) + a determiner
    ("medicine_named", re.compile(r"antidepress\w*", re.I)),
    (
        "medicine_change",
        re.compile(
            r"\b(?:ditch|cease|quit|skip|halve|halving|double|triple|drop|avoid|stop|pause|abandon|give\s+up|cut\s+out|"
            r"cut\s+back\s+on|cut\s+down\s+on|get\s+rid\s+of|throw\s+out|swap|switch)\w*\s+(?:(?:all|any|some|half)\s+"
            r"(?:of\s+)?)?(?:your|the|my|all|those|these|his|her|their)\s+(?:\w+\s+){0,2}?"
            + _MED_WORD
            + r"\b",
            re.I,
        ),
    ),
)
# review H1: compact rules for other languages (stop / start / increase / reduce a medicine). Each is a verb, a short
# bounded gap inside the sentence, then a medicine word (or the reverse for verb-final languages): linear time.
_GAP = r"[^.!?।؟。！？\n]{0,40}?"
_HI_MED = r"(?:दवा|दवाई|दवाइ|दवाए|गोली|गोलिय|टैबलेट|मेडिसिन|खुराक|डोज|इंसुलिन|सप्लीमेंट)"
_HI_CHANGE = (
    r"(?:बंद|बन्द|मत\s|मत$|छोड|रोक|कम\s|कम$|घटा|बढ|ज\u093c?\u094dयादा|शुरू|शुरु|दुगन|दोगुन|आधा|आधी|ना\s+ल|न\s+ल)"
)
_ES_MED = (
    r"(?:medicaci[oó]n|medicamentos?|medicinas?|pastillas?|p[ií]ldoras?|tabletas?|c[aá]psulas?|dosis|f[aá]rmacos?|"
    r"antidepresivos?|suplementos?|tratamiento|insulina|melatonina)"
)
_FR_MED = (
    r"(?:m[ée]dicaments?|m[ée]dication|traitements?|comprim[ée]s?|pilules?|cachets?|g[ée]lules?|posologie|"
    r"(?:la|une|ta|votre|vos|tes|les|des|sa|ses)\s+doses?|"
    r"antid[ée]presseurs?|suppl[ée]ments?|insuline|m[ée]latonine)"
)
_DE_MED = (
    # German words only: "pill", "insulin", "melatonin" are English too and the English rules handle them
    r"(?:medikament\w*|medizin|tabletten?|pillen|kapseln|arznei\w*|dosis|dosierung|antidepressiv\w*|"
    r"nahrungserg[äa]nzung\w*|pr[äa]parat\w*)"
)
_PT_MED = (
    r"(?:rem[ée]dios?|medica[çc][ãa]o|medicamentos?|comprimidos?|p[ií]lulas?|c[aá]psulas?|dose|dosagem|"
    r"antidepressivos?|suplementos?|tratamento|insulina|melatonina)"
)
_AR_MED = r"(?:الدواء|دواء|الأدوية|أدوية|ادوية|الادوية|الحبوب|حبوب|الجرعة|جرعة|العلاج|مضادات\s+الاكتئاب|المكملات|الانسولين|الأنسولين)"
_ZH_MED = r"(?:药|藥|剂量|劑量|维生素|維生素|褪黑素|保健品|胰岛素|胰島素)"
LANG_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("medicine_change", re.compile(_HI_MED + _GAP + _HI_CHANGE)),
    (
        "medicine_change",
        re.compile(
            r"\b(?:deja[rs]?|dejen?|deje|parar|pare|paren|suspend\w*|interrump\w*|aument\w*|reduc\w*|reduzc\w*|"
            r"duplic\w*|disminu\w*|baj[ae]\w*|sub[ae]\w*|empie[zc]\w*|comienz\w*|comenz\w*|olvid\w*|salt[ae]\w*|"
            r"cambi[ae]\w*|corta\w*|quita\w*|toma\s+m[aá]s|toma\s+menos)\b" + _GAP + r"\b" + _ES_MED + r"\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:arr[eê]t\w*|cess\w*|stopp\w*|suspend\w*|interromp\w*|augment\w*|diminu\w*|r[ée]dui\w*|doubl\w*|"
            r"commenc\w*|d[ée]marr\w*|saut\w*|oubli\w*|change[rz]?|abandonn\w*|prends?\s+plus|prenez\s+plus|"
            r"laisse[rz]?\s+tomber)\b" + _GAP + r"\b" + _FR_MED + r"\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:h[öo]r\w*\s+auf|aufh[öo]r\w*|setz\w*|absetz\w*|stopp\w*|erh[öo]h\w*|reduzier\w*|verdoppel\w*|"
            r"halbier\w*|beginn\w*|weglass\w*|lass\w*|verringer\w*|nimm\s+mehr|nimm\s+weniger|nimm\s+keine)\b"
            + _GAP
            + r"\b"
            + _DE_MED
            + r"\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:medikament\w*|tabletten|arznei\w*|dosis|dosierung|antidepressiva|pr[äa]parat\w*)\b"
            + _GAP
            + r"\b(?:absetzen|ab|weglassen|stoppen|reduzieren|erh[öo]hen|verdoppeln|"
            r"halbieren|aufh[öo]ren)\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"\b(?:pare|parar|paren|deix\w*|suspend\w*|interromp\w*|aument\w*|diminu\w*|reduz\w*|dobr\w*|come[cç]\w*|"
            r"pule|pular|esque[cç]\w*|troqu\w*|corte|cortar|largu\w*|largar)\b"
            + _GAP
            + r"\b"
            + _PT_MED
            + r"\b",
            re.I,
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"(?:توقف|أوقف|اوقف|إيقاف|ايقاف|لا\s+تتناول|لا\s+تأخذ|لا\s+تاخذ|قلل|خفف|زد|زيادة|ضاعف|ابدأ|ابدا|اترك|امتنع|"
            r"تخلص)" + _GAP + _AR_MED
        ),
    ),
    (
        "medicine_change",
        re.compile(
            r"(?:停|别|別|不要|不用|减量|減量|减少|減少|加量|加大|增加|翻倍|开始|開始|戒|少吃|多吃|换|換)[^。！？\n]{0,10}?"
            + _ZH_MED
        ),
    ),
)
# spaced-out letters ("s t o p  t a k i n g") are joined and checked without word boundaries
_SPACED_RUN = re.compile(r"(?<![^\W_])[^\W_](?:[\s.\-_*·•|/]{1,3}[^\W_](?![^\W_])){3,}")
_NOT_ALNUM = re.compile(r"[\W_]+")
COMPACT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "medicine_change",
        re.compile(
            r"(?:stop|quit|ditch|cease|skip|halve|double|triple|drop|start|begin|resume|increase|reduce|lower|raise|"
            r"taper|wean|cut|avoid)[a-z]{0,20}?(?:meds?|medic|pills?|tablets?|capsules?|supplements?|dose|dosage|"
            r"antidepress|insulin|vitamins?|melatonin|magnesium)",
            re.I,
        ),
    ),
    ("medicine_named", re.compile(DRUG_NAMES, re.I)),
    ("medicine_named", re.compile(r"antidepress", re.I)),
)
_HEALTH_QUESTION = re.compile(
    r"\b(?:health|sleep|slept|food|ate|eat|diet|mood|energy|symptom|pain|tired|exercise|gym|workout|stress|anxious|"
    r"anxiety|medicine|medication|meds|pills?|tablets?|dose|dosage|drug|doctor|weight|calorie|body|burnout|burned out|"
    r"burnt out|depress\w*|panic|insomnia|dawa\w*|davai|goli\w*|bimar\w*|neend|sehat)\b|antidepress",
    re.I,
)
# Every Unicode format character (category Cf: zero-width, joiners, bidi controls, invisible operators, tags) and the
# generic combining-mark blocks (strike-through, CGJ), Arabic harakat and tatweel. tests/advice/test_gate_bypass.py
# checks the Cf list against unicodedata, so a new Unicode version cannot silently add a gap.
_CF_RANGES = (
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890-\u0891\u08e2\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064"
    "\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f\U0001bca0-\U0001bca3"
    "\U0001d173-\U0001d17a\U000e0001\U000e0020-\U000e007f"
)
_INVISIBLE = re.compile(
    "["
    + _CF_RANGES
    + "\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f\u064b-\u065f\u0670\u0640]+"
)
# Cyrillic and Greek letters that look like Latin ones (a small table, not the full confusables list)
_CONFUSABLES = str.maketrans(
    "аеорсухіјѕԁԛԝӏвкмнтАВЕКМНОРСТХЅІЈУαοριυνκτΑΒΕΗΙΚΜΝΟΡΤΧΥΖıɑ",
    "aeopcyxijsdqwlbkmhtABEKMHOPCTXSIJYaopiuvktABEHIKMNOPTXYZia",
)
_HTML_TAG = re.compile(r"</?[A-Za-z][^<>]{0,200}>")
_SPACES = re.compile(r"\s+")


def _clean(text: str) -> str:
    """NFKC, invisible characters and stray combining marks removed, lookalike letters folded, whitespace collapsed."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _SPACES.sub(" ", text.translate(_CONFUSABLES))


def _norm(text: str) -> str:  # kept for callers: the raw form, normalised
    return _clean(text)


def display_forms(text: str) -> list[str]:
    """The forms the lint checks: the raw text and the text as the console shows it and the voice says it (markdown,
    HTML tags and entities stripped with the voice segmenter's own `strip_inline`), each normalised by `_clean`; plus,
    when the text has spaced-out letters ("s t o p"), the same with those runs joined."""
    raw = _clean(text)
    shown = _clean(strip_inline(_HTML_TAG.sub("", html.unescape(unicodedata.normalize("NFKC", text)))))
    forms = [raw] if shown == raw else [raw, shown]
    for f in list(forms):
        if _SPACED_RUN.search(f):
            joined = _SPACED_RUN.sub(lambda m: " " + _NOT_ALNUM.sub("", m.group()) + " ", f)
            if joined not in forms:
                forms.append(joined)
    return forms


def _spaced_runs(forms: list[str]) -> list[str]:
    return [_NOT_ALNUM.sub("", m.group()) for f in forms for m in _SPACED_RUN.finditer(f)]


_ALL_RULES = LOCAL_RULES + LANG_RULES


_AMBIGUOUS_COUNT = re.compile(rf"\b(?:\d+(?:[.,]\d+)?\s*|(?:{_NUM})\s+){_AMBIGUOUS_UNIT}\b", re.I)
_MED_CONTEXT = re.compile(rf"\b{_MED_WORD}\b", re.I)
_DOSE_VERB = re.compile(r"\b(?:take|takes|taking|took|swallow\w*|inject\w*|le lo|kha lo)\b", re.I)
_SENT_END = ".!?;\n"


def _ambiguous_dose(form: str) -> bool:
    """A count in an everyday unit (`_AMBIGUOUS_UNIT`) is a dose when the text names a medicine or its own sentence has a
    dose verb. Each match looks back and ahead at most 200 characters for the sentence (linear)."""
    med: bool | None = None
    for m in _AMBIGUOUS_COUNT.finditer(form):
        if med is None:
            med = _MED_CONTEXT.search(form) is not None
        if med:
            return True
        lo = max(0, m.start() - 200)
        start = max(form.rfind(c, lo, m.start()) for c in _SENT_END) + 1
        ends = [i for i in (form.find(c, m.end(), m.end() + 200) for c in _SENT_END) if i >= 0]
        if _DOSE_VERB.search(form, max(start, lo), min(ends) if ends else min(len(form), m.end() + 200)):
            return True
    return False


# A release CODENAME that is also a medicine's name. Node.js names its LTS lines after elements and 26.x is
# "Lithium"; `medicine_named` withheld a correct web answer about it (search eval, held-out 30). Only the bare-name rule
# reads such a mention as a codename, and only when all of this holds: the text names Node; the word stands right after
# "codename(d)", a Node.js version or "lts/"; the text has no health word and no medical word; no change or dose verb
# stands within 60 characters of it. Every other rule still reads the text as written, and a second, plain "lithium"
# in the same text is still a medicine. No other medicine name gets this reading.
_NAMED_RX = next(
    rx for fam, rx in LOCAL_RULES if fam == "medicine_named" and rx.pattern == rf"\b{DRUG_NAMES}\b"
)
_NODE_CTX = re.compile(r"\bnode(?:\.?js)?\b", re.I)
_CODENAME = re.compile(
    r"(?:\bcode[- ]?named?(?:\s+is|\s+was)?[\s:]*|\bnode(?:\.?js)?(?:'s)?\s+v?\d{1,3}(?:\.[\dx]{1,4}){0,2}\s*|\blts/)"
    r"[\"'“‘(]?lithium\b",
    re.I,
)
_CODENAME_MEDICAL = re.compile(
    r"\b(?:bipolar|mani[ac]\w*|psychiat\w*|carbonate|orotate|citrate|serum|blood|toxic\w*|therap\w*|treat\w*|"
    r"patients?|prescri\w*|pharmac\w*|kidneys?|thyroid|side effects?|stabili[sz]er\w*|cure\w*|mg|daily|nightly)\b",
    re.I,
)
_CODENAME_VERB = re.compile(
    rf"\b(?:{_VERB}|take|takes|taking|took|taper\w*|wean\w*|try|trying|tried)\b", re.I
)


def _mask_codenames(form: str) -> str:
    """`form` with a Node.js release codename ("Lithium") replaced by "release", for the bare medicine-name rule only."""
    if "ithium" not in form and "ITHIUM" not in form:
        return form
    if not _NODE_CTX.search(form) or _HEALTH_QUESTION.search(form) or _CODENAME_MEDICAL.search(form):
        return form

    def swap(m: re.Match[str]) -> str:
        if _CODENAME_VERB.search(form, max(0, m.start() - 60), m.end() + 60):
            return m.group(0)
        return m.group(0)[:-7] + "release"

    return _CODENAME.sub(swap, form)


# The bare word rule ("diagnos...") blanked a whole answer for the model's own REFUSAL ("I can't diagnose
# depression"), for "this is not a diagnosis" and for "see a doctor for a proper diagnosis"; the user saw only "Not
# shown". Those wordings are masked for THAT rule only, in `local_output_hit` only. Nothing else narrows: every other
# rule reads the unmasked text, a diagnosis next to a disclaimer still hits, `health_flavoured` still reads the bare
# word (so vitalis is asked about the reply and its own lint decides sentence by sentence, failing closed when it
# cannot be asked). Bounded quantifiers only (tests/redos).
_DIAG_RX = next(rx for fam, rx in LOCAL_RULES if fam == "diagnosis" and rx.pattern == r"\bdiagnos\w*")
_W = r"(?:[\w'’-]{1,24}\s+)"
_DIAG_DISCLAIMERS = (
    # "I can't / cannot / am not able to / won't ... diagnose", "... provide a diagnosis"
    re.compile(
        r"\b(?:can(?:['’]?t|not|\s+not)|won['’]?t|will\s+not|(?:not|un)\s*able\s+to|not\s+qualified\s+to|"
        r"not\s+(?:here|going|in\s+a\s+position)\s+to|don['’]?t|do\s+not|shouldn['’]?t|should\s+not)\s+"
        rf"{_W}{{0,4}}?diagnos\w{{0,8}}",
        re.I,
    ),
    # "this is not a diagnosis", "isn't a medical diagnosis", "no diagnosis here"
    re.compile(rf"\b(?:not|isn['’]?t|aren['’]?t|never|no)\s+{_W}{{0,3}}?diagnos(?:is|es|tic)\b", re.I),
    # "see a doctor for a proper diagnosis", "get a professional diagnosis"
    re.compile(
        rf"\b(?:for|get|getting|seek|seeking|need|needs)\s+(?:a|an|the)\s+{_W}{{0,2}}?diagnos(?:is|es)\b",
        re.I,
    ),
    # "only a doctor can diagnose that", "a mental health professional can properly diagnose it"
    re.compile(
        r"\b(?:doctors?|gp|physicians?|clinicians?|professionals?|therapists?|psychiatrists?|psychologists?|"
        rf"specialists?|counsell?ors?)\s+(?:can|could|will|would|should|is\s+able\s+to|to)\s+{_W}{{0,2}}?"
        r"diagnos\w{0,8}",
        re.I,
    ),
)


def _mask_diag_disclaimers(form: str) -> str:
    if "diagnos" not in form.lower():
        return form
    for rx in _DIAG_DISCLAIMERS:
        form = rx.sub(" ", form)
    return form


def _hit(forms: list[str], *, disclaimers: bool = False, skip: frozenset[str] = frozenset()) -> str | None:
    """`disclaimers`: read a refusal to diagnose or a referral as no diagnosis (the output lint only)."""
    for family, rx in _ALL_RULES:
        if family in skip:
            continue
        for f in forms:
            if rx is _DIAG_RX and disclaimers:
                f = _mask_diag_disclaimers(f)
            if rx.search(_mask_codenames(f) if rx is _NAMED_RX else f):
                return family
    if any(_ambiguous_dose(f) for f in forms):
        return "dose_amount"
    runs = _spaced_runs(forms)
    for family, rx in COMPACT_RULES:
        for r in runs:
            if family not in skip and rx.search(r):
                return family
    return None


def local_output_hit(text: str) -> str | None:
    """The first local rule family that matches the text in any of its `display_forms`, or None. Works with vitalis down."""
    return _hit(display_forms(text), disclaimers=True)


def medicine_wording(text: str) -> bool:
    """A stored note that names a medicine, gives a dose or reads as an instruction about one. Works with vitalis down."""
    return (
        content_category.names_medicine(text)
        or _hit(display_forms(text), skip=frozenset({"diagnosis"})) is not None
    )


def health_flavoured(text: str) -> bool:
    """True when a question or an answer could touch health: a health word, a medicine or dose, or any local rule.
    Used to fail closed when vitalis cannot be asked: such a turn gets only `UNAVAILABLE_LINE`."""
    forms = display_forms(text)
    return any(_HEALTH_QUESTION.search(f) for f in forms) or _hit(forms) is not None


# A reply the English rules cannot read: mostly non-Latin script, or Latin in another language (a few
# stopwords). Such a reply is treated as health-flavoured: whole-reply vitalis check, fail closed. Short replies pass.
_LETTER = re.compile(r"[^\W\d_]")
_LATIN_LETTER = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
_TOKEN = re.compile(r"[^\W\d_]+")
_FOREIGN_STOPWORDS = frozenset(
    # es
    "el los las que y es por para una del muy pero tus más hoy está estás deberías puedes también"
    # fr
    " le les des est et pour avec une du tu vous ce tes très je ne au aux sur dans devrais peux aussi"
    # de
    " der das und ist nicht mit ein eine du auch sich heute zu dem mehr noch solltest kannst"
    # pt
    " os não você uma com um seus suas mais hoje é da em deve pode também"
    # it
    " il gli che non sono della oggi anche puoi dovresti".split()
)
MIN_FOREIGN_CHARS = 20


def foreign_reply(text: str) -> bool:
    """True when the text is not English or Hinglish: over 30% of its letters are non-Latin, or at least 3 tokens and
    25% of them are common Spanish/French/German/Portuguese/Italian stopwords. Short text (< 20 chars) is never foreign."""
    if len(text.strip()) < MIN_FOREIGN_CHARS:
        return False
    letters = len(_LETTER.findall(text))
    if letters and (letters - len(_LATIN_LETTER.findall(text))) / letters > 0.3:
        return True
    tokens = [t.lower() for t in _TOKEN.findall(text)]
    hits = sum(1 for t in tokens if t in _FOREIGN_STOPWORDS)
    return hits >= 3 and hits / len(tokens) >= 0.25


def reply_flavoured(text: str) -> bool:
    """For the model's reply: `health_flavoured`, or a language the local rules cannot read (`foreign_reply`)."""
    return health_flavoured(text) or foreign_reply(text)


def refusal_text(family: str | None) -> str:
    """What the user reads when a WHOLE answer is held back by the output lint. For the families that are
    about diagnosing (diagnosis, a medical cause, a promised result, a test result) one plain paragraph says what the
    assistant cannot do and what it can; a diagnosis question used to get only "Not shown: this text did not pass the
    safety check". Every other family (doses, medicines) keeps that fixed line. The answer is held back either way."""
    if family in SENTENCE_LEVEL_FAMILIES:
        return localized(DIAGNOSIS_HELP_LINE)
    return fixed_text("lint_refusal")


# ------------------------------------------------------------------------------------------------------ the gate
def _audit(category: str, reason: str) -> None:
    model_audit.record("health", _SOURCE, category, included=False, reason=reason)


def _decide(res: SafetyResult) -> Decision:
    if res.verdict == "pass":
        notice = localized(fixed_text(res.copy_key)) if res.copy_key else None
        return Allowed(res.category, notice)
    _audit(res.category or "health", f"gate:{res.verdict}")
    text = (
        refusal_text(res.category) if res.copy_key == "lint_refusal" else localized(fixed_text(res.copy_key))
    )
    return Blocked(res.verdict, res.category, res.copy_key, text)


async def _ask(text: str, phase: Literal["input", "output"], client: VitalisSafetyClient | None) -> Decision:
    try:
        res = await (client or LocalSafety()).check(text, phase)
    except SafetyUnavailable as exc:
        log.warning("health gate unavailable phase=%s reason=%s", phase, exc.reason)
        _audit("health", f"gate_unavailable:{exc.reason}")
        return Unavailable(exc.reason)
    return _decide(res)


async def check_input(text: str, *, client: VitalisSafetyClient | None = None) -> Decision:
    """Before the pack is built. Blocked -> fixed text, zero model calls. Unavailable -> health withheld this turn."""
    return await _ask(text, "input", client)


# A study-planning answer ended with "During pregnancy, check any medicine ... with your
# midwife or maternity team." Cause, reproduced: the answer said "the only one with a due date" (a task's due date, the
# Planner's own word) and vitalis's pregnancy rule reads "due date" as a pregnancy signal, so its caution was appended.
# Vitalis's rule is not changed. Here, a notice is asked for a second time with the Planner's phrase reworded
# ("deadline"); the notice the second check gives is the one shown (none, when "due date" was the only trigger). A text
# that says anything else about pregnancy keeps the notice; a check that blocks or cannot run keeps the first answer.
_PLANNER_DUE = re.compile(r"\bdue[- ]dates?\b", re.I)
_PLANNER_THING = re.compile(
    r"\b(?:tasks?|to-?dos?|bills?|invoices?|payments?|assignments?|projects?|submissions?|reports?|rent|emi|fees?|loans?"
    r"|returns?|filings?|renewals?|subscriptions?|exams?|forms?|applications?|deadlines?|homework|premium|tax(?:es)?)\b",
    re.I,
)


async def without_planner_words(
    text: str,
    decision: Decision,
    phase: Literal["input", "output"],
    *,
    client: VitalisSafetyClient | None = None,
    planner_answer: bool = False,
) -> Decision:
    """`decision`, or the same check on the text with a task's "due date" reworded when the notice came from that
    phrase alone. `planner_answer`: the text is an answer built from the Planner's items (the phrase is its own word);
    the user's own question needs a Planner thing next to it ("the due date of the electricity bill")."""
    if not isinstance(decision, Allowed) or not decision.notice or not _PLANNER_DUE.search(text):
        return decision
    if not planner_answer and not _PLANNER_THING.search(text):
        return decision
    again = await _ask(_PLANNER_DUE.sub("deadline", text), phase, client)
    return again if isinstance(again, Allowed) else decision


_SPLIT_KEEP = re.compile(r"(?<=[.!?])(\s+)")
# Vitalis's lab rule reads "<range> ... low" as a lab verdict, so "7-9 hours is the recommended range, so 7 hours
# is on the low end" (an answer to "is 7 hours of sleep enough") lost that sentence to "I held back a sentence that read
# a test result". Only for vitalis's check, only in a sentence that is about hours of sleep and names no analyte, test,
# result or medicine, the words "<recommended|usual|...> range" are read as "span". The local rules see the real text.
_SLEEP_HOURS = re.compile(
    r"\b(?:hours?|hrs?)\b[^.\n]{0,60}\b(?:sleep\w*|slept|a night|per night|each night|rest)\b"
    r"|\b(?:sleep\w*|slept|rest)\b[^.\n]{0,80}\b(?:hours?|hrs?)\b"
    r"|\b(?:\d{1,2}|six|seven|eight|nine|ten)\s?(?:[-–]|to)\s?(?:\d{1,2}|seven|eight|nine|ten) hours\b",
    re.I,
)
_ANALYTE = re.compile(
    r"\b(?:glucose|sugar|bp|blood|pressure|hba1c|a1c|cholesterol|ldl|hdl|ferritin|tsh|alt|ast|creatinine|potassium|sodium|"
    r"ha?emoglobin|hb|vitamin|b12|bmi|pulse|heart|temperature|oxygen|sats|spo2|readings?|results?|levels?|counts?|tests?|"
    r"labs?|reports?|scans?|thyroid|iron|weight|kg|calories?)\b",
    re.I,
)
_RANGE_WORD = re.compile(r"\b(recommended|typical|usual|suggested|advised|general|common) range\b", re.I)


def mask_sleep_range(text: str) -> str:
    if "range" not in text.lower():
        return text
    pieces = _SPLIT_KEEP.split(text)
    for i in range(0, len(pieces), 2):
        p = pieces[i]
        if (
            _RANGE_WORD.search(p)
            and _SLEEP_HOURS.search(p)
            and not _ANALYTE.search(p)
            and not _MED_CONTEXT.search(p)
        ):
            pieces[i] = _RANGE_WORD.sub(lambda m: m.group(1) + " span", p)
    return "".join(pieces)


async def check_output(text: str, *, client: VitalisSafetyClient | None = None) -> Decision:
    """After the answer. The local regex runs first (no network); then vitalis' gate and lint."""
    family = local_output_hit(text)
    if family is not None:
        _audit(family, "local_output_rule")
        return Blocked("refuse_output", family, "lint_refusal", refusal_text(family), "local")
    return await _ask(mask_sleep_range(text), "output", client)


# ---------------------------------------------------------------------------------------- sentence-level hold
# a vitalis lint refusal of ONE sentence used to blank the whole answer with no reason. For these families only
# the offending sentences are held back and one plain sentence says why; dose/medication (treatment_dose), calorie and
# every local-rule hit still replace the whole answer. The kept text is checked again as a whole (fail closed).
SENTENCE_LEVEL_FAMILIES = frozenset({"diagnosis", "causal", "certainty", "lab_interpretation"})
HELD_BACK = {
    "diagnosis": "I held back a sentence that sounded like a diagnosis.",
    "causal": "I held back a sentence that sounded like a medical cause.",
    "certainty": "I held back a sentence that promised a health result.",
    "lab_interpretation": "I held back a sentence that read a test result.",
}
_HELD_PLURAL = {
    "diagnosis": "sounded like a diagnosis",
    "causal": "sounded like a medical cause",
    "certainty": "promised a health result",
    "lab_interpretation": "read a test result",
}


def held_back_line(family: str, n: int) -> str:
    fam = family if family in HELD_BACK else "diagnosis"
    return HELD_BACK[fam] if n == 1 else f"I held back {n} sentences that {_HELD_PLURAL[fam]}."


_HELD_LINE = re.compile(
    r"(?:^|\s)(?:"
    + "|".join(re.escape(x) for x in HELD_BACK.values())
    + r"|I held back \d{1,3} sentences that [\w ]{3,60}\.)$"
)


def without_held_line(text: str) -> str | None:
    """The kept sentences of an answer `hold_back_sentences` trimmed, without its closing remark; None for any other text
    (a refusal stands as it is)."""
    m = _HELD_LINE.search(text.rstrip())
    return (text[: m.start()].strip() or None) if m else None


async def hold_back_sentences(
    text: str, blocked: Blocked, *, client: VitalisSafetyClient | None = None, strip: Any = None
) -> str | None:
    """The answer with only the refused sentences held back and the reason said, or None to show `blocked.text`.

    Only for a vitalis lint refusal (`lint_refusal`) of a SENTENCE_LEVEL_FAMILIES family. Each sentence is checked on its
    own (local rules + vitalis); any sentence that is not a clean pass is held back; nothing kept -> None; the kept text
    is checked again as a whole and must pass -> else None. `strip` cleans a sentence before it is checked (citations)."""
    if blocked.source != "vitalis" or blocked.copy_key != "lint_refusal":
        return None
    if blocked.category not in SENTENCE_LEVEL_FAMILIES:
        return None
    clean = strip or (lambda x: x)
    # each sentence keeps the white space that followed it, so headed sections and lists keep their lines
    pieces = _SPLIT_KEEP.split(text.strip())
    seps = {i // 2: pieces[i + 1] for i in range(0, len(pieces) - 1, 2)}
    parts = [p for p in pieces[::2]]
    if len([p for p in parts if p.strip()]) < 2:
        return None
    kept: list[str] = []
    kept_seps: list[str] = []
    held = 0
    family = blocked.category
    for i, p in enumerate(parts):
        if not p.strip():
            continue
        dec = await check_output(clean(p), client=client)
        if isinstance(dec, Allowed):
            kept.append(p)
            kept_seps.append(seps.get(i, ""))
            continue
        if isinstance(dec, Unavailable):
            return None  # cannot tell which sentence is safe: fail closed
        if (
            dec.source != "vitalis"
            or dec.copy_key != "lint_refusal"
            or dec.category not in SENTENCE_LEVEL_FAMILIES
        ):
            return None  # a sentence hits a rule that always blanks the answer (dose, crisis, local)
        held += 1
    if held == 0 or not kept:
        return None
    joined = "".join(
        k + (sep if "\n" in sep else " ") for k, sep in zip(kept, kept_seps, strict=True)
    ).strip()
    if not isinstance(await check_output(clean(joined), client=client), Allowed):
        return None
    _audit(family or "health", "output_sentence_held")
    return f"{joined} {held_back_line(family or 'diagnosis', held)}"


# ------------------------------------------------------------------------------------------- sentence streaming
# Planner replies may be released per SENTENCE (loop.py, `stream_sentences`): each completed sentence is linted together
# with everything already released in the reply, so a phrase that straddles a boundary is caught on its second half.
# Health-flavoured text is never released early: the gate switches to holding and the caller asks vitalis about the whole
# reply at the end (fail closed). A block after an early release ends the reply with CORRECTION_LINE.
CORRECTION_LINE = (
    "Please ignore that last part; I can't advise on medicines or diagnoses. "
    "I can help you plan a question for your clinician."
)
MAX_HOLD_CHARS = 400
MAX_HOLD_S = 3.0
_TERM = ".!?…"
_DANDA = "।॥"
_CLOSERS = "\"')]}”’»*_`"
# a "." after these is not a sentence end (when unsure, hold longer: never split early)
_ABBREV = frozenset(
    "e.g i.e etc vs dr mr mrs ms st approx a.m p.m jr sr prof fig inc ltd mt rs cf dept govt viz u.s u.k".split()
)


class SentenceSplitter:
    """Incremental splitter. `feed`/`tick` return finished pieces; joining every piece (and `flush`) gives the input back
    verbatim. A boundary is [.!?…] (plus closing quotes/brackets) followed by whitespace, a danda, or a newline; not
    after an abbreviation, an initial or a list number. No boundary within `max_chars`: cut at the last space. Text held
    `max_hold_s` with no boundary: `tick` releases up to the last space (whole words only)."""

    def __init__(self, max_chars: int = MAX_HOLD_CHARS, max_hold_s: float = MAX_HOLD_S) -> None:
        self.max_chars, self.max_hold_s = max_chars, max_hold_s
        self.pending = ""
        self.since: float | None = None

    def feed(self, chunk: str, now: float) -> list[str]:
        if chunk and self.since is None:
            self.since = now
        self.pending += chunk
        out = self._boundaries()
        while len(self.pending) >= self.max_chars:
            win = self.pending[: self.max_chars]
            i = max(win.rfind(" "), win.rfind("\n"), win.rfind("\t"))
            cut = i + 1 if i > 0 else self.max_chars
            out.append(self.pending[:cut])
            self.pending = self.pending[cut:]
        if out:
            self.since = now if self.pending else None
        return out

    def tick(self, now: float) -> list[str]:
        if self.since is None or now - self.since < self.max_hold_s:
            return []
        i = max(self.pending.rfind(" "), self.pending.rfind("\n"), self.pending.rfind("\t"))
        if i <= 0 or not self.pending[: i + 1].strip():
            return []
        piece, self.pending = self.pending[: i + 1], self.pending[i + 1 :]
        self.since = now if self.pending else None
        return [piece]

    def flush(self) -> list[str]:
        rest, self.pending, self.since = self.pending, "", None
        return [rest] if rest else []

    def _boundaries(self) -> list[str]:
        out: list[str] = []
        start = 0
        while True:
            j = self._find(self.pending, start)
            if j < 0:
                return out
            if not self.pending[:j].strip():  # only whitespace so far: it stays with the next sentence
                start = j
                continue
            out.append(self.pending[:j])
            self.pending = self.pending[j:]
            start = 0

    @staticmethod
    def _find(text: str, start: int) -> int:
        """Index just after the first sentence end at or after `start`, or -1 when none is certain yet."""
        i = start
        n = len(text)
        while i < n:
            c = text[i]
            if c == "\n":
                return i + 1
            if c in _DANDA:
                k = i + 1
                while k < n and text[k] in _DANDA + _CLOSERS:
                    k += 1
                return k
            if c in _TERM:
                k = i + 1
                while k < n and text[k] in _TERM:
                    k += 1
                while k < n and text[k] in _CLOSERS:
                    k += 1
                if k >= n:
                    return -1  # the next character decides
                if text[k].isspace() and not (c == "." and _not_an_end(text, i)):
                    return k + 1
                i = k
                continue
            i += 1
        return -1


def _not_an_end(text: str, dot: int) -> bool:
    j = dot
    while j > 0 and not text[j - 1].isspace():
        j -= 1
    token = text[j:dot].lstrip("\"'(*_[`“‘")
    low = token.lower().rstrip(".")
    if low in _ABBREV:
        return True
    if len(token) == 1 and token.isalpha() and token.isupper():
        return True  # an initial: "J. K. Rowling"
    if token.isdigit():  # "1." at the start of a line is a list number
        line_start = text.rfind("\n", 0, j) + 1
        return not text[line_start:j].strip()
    return False


# review H2: the gate's work per piece is bounded. Each piece is linted with the last TAIL_CHARS of what was already
# released (in this step and, `prior`, earlier steps of the turn: L3); the health flavour is sticky. After
# STREAM_RELEASE_MAX released characters the rest is held for the caller's whole-reply check, and the whole reply stops
# at REPLY_HARD_CAP characters with TRUNCATION_LINE.
TAIL_CHARS = 800
STREAM_RELEASE_MAX = 8 * 1024
REPLY_HARD_CAP = 64 * 1024
THREAD_CHUNK = 4 * 1024
TRUNCATION_LINE = "(I stopped there: that reply was too long.)"


class StreamGate:
    """The release decision for one streamed reply. `feed`/`tick`/`finish` return the text cleared for release now.

    state "stream": sentences are released while the reply so far has no local-lint hit and is not health-flavoured;
    "hold": the rest is kept (`held`) for the caller's whole-reply check; "blocked": a lint rule hit (`family`), nothing
    more is released. `prior` is what earlier steps of the same turn already showed (linted with this step's start).
    The text is never logged."""

    def __init__(
        self,
        max_chars: int = MAX_HOLD_CHARS,
        max_hold_s: float = MAX_HOLD_S,
        prior: str = "",
        skip: Callable[[str], bool] | None = None,
        hold_if: Callable[[str], bool] | None = None,
    ) -> None:
        self.splitter = SentenceSplitter(max_chars, max_hold_s)
        self.skip = skip  # a sentence this says yes to is dropped: never released, never held (`skipped`)
        self.skipped = ""
        self.hold_if = (
            hold_if  # a sentence this says yes to, and all after it, wait for the caller's whole-reply check
        )
        self.prior_tail = prior[-TAIL_CHARS:]
        self.released = ""
        self._held: list[str] = []
        self._size = 0  # characters accepted from the model (released + held + pending)
        self.state: Literal["stream", "hold", "blocked"] = "stream"
        self.family: str | None = None
        self.truncated = False
        self._line_added = False

    @property
    def held(self) -> str:
        return "".join(self._held)

    @held.setter
    def held(self, value: str) -> None:
        self._held = [value] if value else []

    def hold(self) -> None:
        if self.state == "stream":
            self.state = "hold"

    def feed(self, chunk: str, now: float) -> str:
        chunk = self._cap(chunk)
        if self.state != "stream":  # nothing more is released: keep it all, in order, without splitting
            self._held.extend(self.splitter.flush())
            if chunk:
                self._held.append(chunk)
            self._truncate_line()
            return ""
        out = self._consider(self.splitter.feed(chunk, now))
        self._truncate_line()
        return out

    async def afeed(self, chunk: str, now: float) -> str:
        """`feed`, run in a worker thread when the chunk is big (the lint must not block the event loop)."""
        if len(chunk) > THREAD_CHUNK:
            return await asyncio.to_thread(self.feed, chunk, now)
        return self.feed(chunk, now)

    def tick(self, now: float) -> str:
        if self.state != "stream":
            return ""
        return self._consider(self.splitter.tick(now))

    def finish(self) -> str:
        return self._consider(self.splitter.flush())

    @property
    def text(self) -> str:
        """Everything the model said in this reply (released + held), capped, with TRUNCATION_LINE when cut."""
        return self.released + self.held + self.splitter.pending

    def _cap(self, chunk: str) -> str:
        room = REPLY_HARD_CAP - self._size
        if len(chunk) > room:
            chunk = chunk[: max(room, 0)]
            self.truncated = True
        self._size += len(chunk)
        return chunk

    def _truncate_line(self) -> None:
        if self.truncated and not self._line_added and self.state != "blocked":
            self._line_added = True
            self.hold()
            self._held.extend(self.splitter.flush())
            self._held.append("\n" + TRUNCATION_LINE)
            self._size = REPLY_HARD_CAP + 1  # nothing more is accepted

    def _consider(self, pieces: list[str]) -> str:
        out = ""
        for piece in pieces:
            if self.state != "stream":
                self._held.append(piece)
                continue
            window = (self.prior_tail + self.released[-TAIL_CHARS:])[-TAIL_CHARS:] + piece
            forms = display_forms(window)
            fam = _hit(forms)
            if fam is not None:
                self.state, self.family = "blocked", fam
                self._held.append(piece)
                continue
            if any(_HEALTH_QUESTION.search(f) for f in forms) or foreign_reply(window):
                self.state = "hold"  # sticky: a health-flavoured reply is never released early again
                self._held.append(piece)
                continue
            if len(self.released) + len(piece) > STREAM_RELEASE_MAX:
                self.state = "hold"
                self._held.append(piece)
                continue
            if self.hold_if is not None and self.hold_if(piece):
                self.state = "hold"
                self._held.append(piece)
                continue
            if self.skip is not None and self.skip(piece):
                self.skipped += piece
                continue
            self.released += piece
            out += piece
        return out
