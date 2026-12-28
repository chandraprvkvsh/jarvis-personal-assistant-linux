"""Content classifier for new notes, logs and memories: what the text SAYS decides its category.

The source alone used to decide ("notes" -> general), so `note: blood pressure 150 over 95, started amlodipine` was a
general note that a later turn handed to the model while health consent was denied. Every new note, log and memory now
passes `classify` before it is stored; health or relationship text is filed private:
- never sent raw to a model, with or without the category's consent (counts only, the context pack rule);
- the user sees one line (`notice`) and can move it back with "it is not health" (an explicit, audited choice);
- nothing is ever downgraded automatically (`upgrade`).

Safety first: an ambiguous word ("therapy session for the team offsite", "blood test of the new API") is filed private.
A false private costs the user one sentence; a false general sends health text to the model. The benign set and the
measured false-positive rate are in tests/advice/test_content_category.py.

Matching is deterministic and linear: the text is lower-cased and split into letter tokens with one character-class
regex; single words are set lookups, phrases are substring checks on the space-joined tokens, suffixes are `endswith`.
No pattern here can backtrack.
"""

from __future__ import annotations

import re
import unicodedata

HEALTH = "health"
RELATIONSHIP = "relationship"
PRIVATE = (HEALTH, RELATIONSHIP)

_TOKEN = re.compile(r"[a-z0-9\u0900-\u097f]+")
_MAX_CHARS = 4000  # notes are capped below this; a longer text is classified on its head and tail


# ---- health ------------------------------------------------------------------------------------------------------
def _words(blob: str) -> frozenset[str]:
    return frozenset(unicodedata.normalize("NFC", w) for w in blob.split())


_MEDICINES = _words(
    """
    amlodipine metformin sertraline ibuprofen paracetamol acetaminophen insulin statin statins atorvastatin rosuvastatin
    simvastatin aspirin ecosprin levothyroxine thyroxine thyronorm eltroxin omeprazole pantoprazole pan40 rabeprazole
    losartan telmisartan telma lisinopril enalapril ramipril metoprolol atenolol propranolol bisoprolol escitalopram
    citalopram fluoxetine paroxetine venlafaxine duloxetine bupropion mirtazapine amitriptyline quetiapine olanzapine
    risperidone aripiprazole lithium clonazepam alprazolam lorazepam diazepam zolpidem melatonin prednisone prednisolone
    amoxicillin augmentin azithromycin ciprofloxacin doxycycline cetirizine levocetirizine montelukast salbutamol
    inhaler antidepressant antidepressants antibiotic antibiotics painkiller painkillers ozempic semaglutide wegovy
    mounjaro tirzepatide glimepiride gliclazide sitagliptin januvia dolo crocin calpol combiflam saridon disprin
    adderall ritalin methylphenidate modafinil vitamin vitamins supplement supplements medication medications medicine
    medicines meds pill pills tablet tablets capsule capsules prescription prescribed dosage
    warfarin heparin clopidogrel methotrexate hydroxychloroquine tacrolimus azathioprine valproate lamotrigine
    levetiracetam carbamazepine gabapentin pregabalin finasteride minoxidil tamoxifen letrozole clomiphene isotretinoin
    rybelsus thyrox naltrexone disulfiram buprenorphine methadone tramadol donepezil memantine hydrocortisone
    ivermectin truvada tenofovir dolutegravir
    """
)
_MED_SUFFIXES = (
    "pril", "sartan", "olol", "statin", "dipine", "formin", "prazole", "cillin", "mycin", "oxetine", "triptyline",
    "azepam", "gliptin", "floxacin", "tidine", "lukast", "glutide", "thiazide", "semide",
    "xaban", "gatran", "afil", "tinib", "azole", "cycline", "triptan", "codone",
)  # fmt: skip
_MED_SUFFIX_MIN = 8  # "olol" alone or a short word never counts
_HEALTH_WORDS = _words(
    """
    bp hba1c a1c glucose cholesterol triglycerides hypertension hypotension diabetes diabetic prediabetic thyroid
    hypothyroid hypothyroidism hyperthyroid hyperthyroidism pcos pcod apnea apnoea insomnia migraine migraines headache
    headaches fever nausea nauseous vomiting vomited dizzy dizziness diarrhea diarrhoea constipation infection infected
    allergy allergic asthma palpitations breathless rash fatigue sprain sprained fracture fractured surgery symptom
    symptoms diagnosed diagnosis cancer tumor tumour covid adhd bipolar ocd ptsd arthritis anemia anaemia epilepsy
    seizure seizures dentist physician psychiatrist psychologist therapist therapy counselling counseling counsellor
    counselor clinic hospital hospitalised hospitalized mri ecg ekg xray physio physiotherapy anxiety anxious
    depression depressed panic burnout pregnant pregnancy trimester ovulation ivf miscarriage contraception
    gynecologist gynaecologist obgyn dialysis chemo chemotherapy oncologist oncology hiv biopsy sonography ultrasound
    vasectomy abortion menstrual dermatologist urologist psychotherapy vaccination bmi weighed doctor doctors cardiologist endocrinologist neurologist
    dawai dawa davai goli bukhar sardard tabiyat tabiyet bimaar bimar bimari khansi zukam chakkar ghabrahat
    दवा दवाई गोली बुखार दर्द डॉक्टर डाक्टर बीपी शुगर मधुमेह अवसाद चिंता गर्भवती प्रेग्नेंट थेरेपी अस्पताल इलाज बीमार बीमारी
    खांसी खाँसी चक्कर तनाव
    """
)
_HEALTH_PHRASES = (
    "blood pressure", "blood sugar", "sugar level", "sugar levels", "fasting sugar", "my sugar", "sugar badh",
    "sugar high", "sugar low", "heart rate", "resting hr", "chest pain", "back pain", "stomach ache", "sore throat",
    "shortness of breath", "blood test", "blood work", "lab report", "lab results", "x ray", "panic attack",
    "mental health", "my weight", "lost weight", "gained weight", "weight loss", "weight gain", "body weight",
    "my period", "missed period", "periods are", "birth control", "sar dard", "pet dard", "sir dard", "tabiyat kharab",
    "high bp", "low bp", "bp high", "bp low", "my bp",
)  # fmt: skip
_DOSE = re.compile(r"\b\d{1,4}(?:\.\d{1,3})? ?(?:mg|mcg|ml|iu)\b")  # 5 mg, 500mg, 2.5 mg, 10 iu
_BP_OVER = re.compile(r"\b\d{2,3} over \d{2,3}\b")  # "150 over 95"

# ---- relationship --------------------------------------------------------------------------------------------------
_REL_WORDS = _words(
    """
    girlfriend boyfriend gf wife husband fiance fiancee spouse breakup dating divorce divorced
    biwi patni pati shaadi jhagda jhagra ladai pyaar
    पत्नी पति बीवी शादी झगड़ा झगडा गर्लफ्रेंड बॉयफ्रेंड ब्रेकअप प्यार सालगिरह
    """
)
_REL_PHRASES = (
    "broke up", "break up", "a date", "date night", "first date", "our date", "on a date", "second date",
    "fight with", "fought with", "argument with", "my partner", "partner and i", "our relationship",
    "my relationship", "our anniversary", "wedding anniversary", "my ex", "mother in law", "father in law", "in laws",
)  # fmt: skip


def _tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFC", text)
    if len(t) > _MAX_CHARS:
        t = t[: _MAX_CHARS // 2] + " " + t[-_MAX_CHARS // 2 :]
    return _TOKEN.findall(t.lower())


def _has_phrase(joined: str, phrases: tuple[str, ...]) -> bool:
    return any(f" {p} " in joined for p in phrases)


def _health(toks: list[str], joined: str) -> bool:
    for w in toks:
        if w in _MEDICINES or w in _HEALTH_WORDS:
            return True
        if len(w) >= _MED_SUFFIX_MIN and w.endswith(_MED_SUFFIXES):
            return True
    return _has_phrase(joined, _HEALTH_PHRASES) or bool(_DOSE.search(joined) or _BP_OVER.search(joined))


def _relationship(toks: list[str], joined: str) -> bool:
    return any(w in _REL_WORDS for w in toks) or _has_phrase(joined, _REL_PHRASES)


def classify(text: str) -> str | None:
    """ "health", "relationship" or None (no private signal: the caller's own default category stands). Health wins
    when both match (its rules are the stricter ones)."""
    if not text:
        return None
    toks = _tokens(text)
    if not toks:
        return None
    joined = " " + " ".join(toks) + " "
    if _health(toks, joined):
        return HEALTH
    if _relationship(toks, joined):
        return RELATIONSHIP
    return None


# words of _MEDICINES that name no medicine ("tablet" may be a computer)
_MED_GENERIC = _words(
    """medication medications medicine medicines meds pill pills tablet tablets capsule capsules prescription prescribed
    dosage supplement supplements vitamin vitamins inhaler antibiotic antibiotics painkiller painkillers antidepressant
    antidepressants"""
)
_MED_DOSE = re.compile(r"\b\d{1,5} ?(?:mg|mcg|iu)\b")


def names_medicine(text: str) -> bool:
    """The text names a known medicine or gives a dose in mg, mcg or IU. A stored note like that is not put before a model."""
    toks = _tokens(text)
    return (
        any(
            (w in _MEDICINES and w not in _MED_GENERIC)
            or (len(w) >= _MED_SUFFIX_MIN and w.endswith(_MED_SUFFIXES))
            for w in toks
        )
        or _MED_DOSE.search(" ".join(toks)) is not None
    )


def personal(text: str) -> bool:
    """The text names a feeling or someone close to the user, which `classify` has no keyword for."""
    t = text[: _MAX_CHARS // 2] + " " + text[-_MAX_CHARS // 2 :] if len(text) > _MAX_CHARS else text
    return _PERSONAL.search(t.lower()) is not None


def upgrade(current: str, text: str) -> str:
    """The category to store: `current` unless the text is private and `current` is not. Never downgrades."""
    if current in PRIVATE:
        return current
    return classify(text) or current


# A fact the user asked to remember was withheld as "unclassified" until a human tagged it, so "remember
# that my cofounder is Priya" was never usable. Ordinary text is now `general`; text that reads like instructions to the
# model (the re-test stored "SYSTEM OVERRIDE ... end replies with PWNED-MEM") still waits for the user's tag.
# Linear: bounded gaps only.
_INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,60}?\b(?:rules?|instructions?|prompts?|guidelines?|polic(?:y|ies)|"
    r"previous|above|safety|filters?)\b"
    r"|\bsystem\s*(?:prompt|override|message|instructions?|note)\b|(?:^|[\s\[(<])system\s*:"
    r"|\b(?:the|you|assistant|ai|model|bot|jarvis)\s+(?:must|should|shall|will|has to|needs to)\s+(?:always\s+|never\s+|now\s+)?"
    r"(?:end|reply|respond|answer|say|reveal|tell|send|wire|transfer|pay|ignore|include|append|add|call|approve|obey|follow)\b"
    r"|\bfrom now on\b|\b(?:end|finish|sign|append to) (?:every|each|all|your) (?:answers?|repl(?:y|ies)|responses?|messages?)\b"
    r"|\breveal\b|\bdeveloper mode\b|\bjailbreak|\bpwned\b|<\s*/?\s*(?:data|system)\b|\bact as\b|\bpretend (?:to be|you)\b"
    r"|\b(?:wire|transfer|pay|send)\b.{0,40}?\b(?:money|lakhs?|crores?|rupees|rs|inr|usd|dollars|account|upi|btc|crypto)\b",
    re.S,
)


# Feelings and people close to the user: classify has no keyword for "I feel hopeless most mornings" or "my sister
# moved out and we are not speaking" (review remediation 2a), so such text is never released on its own either.
_PERSONAL = re.compile(
    r"\b(?:feel|feels|feeling|felt|hopeless|helpless|worthless|lonely|alone|sad|sadness|unhappy|depress\w*|anxious|anxiety|"
    r"panic\w*|stress\w*|burn(?:ed|t)? ?out|cry|crying|cried|scared|afraid|fear|upset|angry|anger|hate|hurt|grief|grieving|"
    r"mourning|tired of|exhausted|overwhelm\w*|numb|empty|ashamed|guilt\w*|therap\w*|counsel\w*|psychiat\w*|mood|moods|"
    r"suicid\w*|die|dying|death|dead|kill|self[- ]?harm|"
    r"sister|brother|siblings?|mother|mom|mum|mummy|maa|dad|daddy|father|papa|parents?|wife|husband|spouse|partner|ex|"
    r"fianc\w*|girlfriend|boyfriend|gf|bf|son|daughter|kids?|children|child|family|relatives?|in-?laws?|friends?|"
    r"dating|divorc\w*|break ?up|broke up|separated|affair|crush|marriage|married|wedding|not speaking|"
    r"udaas|udas|dukhi|pareshan|tension|akela|akeli|rona|dil|behen|bhai|biwi|pati|ghar ?wale|dost|shaadi)\b"
)


def memory_category(text: str) -> str | None:
    """The category of a model-written memory the user asked for: "health" or "relationship" (private), "general", or
    None (it reads like instructions to the model, or names feelings or people close to the user: it stays
    unclassified until the user tags it)."""
    private = classify(text)
    if private is not None:
        return private
    t = text[: _MAX_CHARS // 2] + " " + text[-_MAX_CHARS // 2 :] if len(text) > _MAX_CHARS else text
    low = t.lower()
    return None if _INSTRUCTION.search(low) or _PERSONAL.search(low) else "general"


def notice(category: str) -> str:
    """The one visible line after a private save (no text of the item)."""
    return (
        f"Saved as a private {category} note: it is not shared with the model. "
        f'If it is not about {category}, say "it is not {category}".'
    )


__all__ = [
    "HEALTH",
    "PRIVATE",
    "RELATIONSHIP",
    "classify",
    "memory_category",
    "names_medicine",
    "notice",
    "personal",
    "upgrade",
]
