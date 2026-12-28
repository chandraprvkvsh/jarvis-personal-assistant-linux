"""The 128-word list for spoken approval codes: two words drawn at random, about 14 bits.

Curated by evidence, not taste. Every word is at least 3 edits from every other word (so one mis-heard letter never
turns one word into another), none is a grammar word, a session stop word or near the wake phrase, and each was heard
as itself in all 6 trials of a round trip through Kokoro (af_heart, af_bella, bf_emma) and faster-whisper (base.en and
small.en), spoken as "confirm <word> <partner>". Of 187 candidates 148 passed all six trials; 39 were dropped
(for example "tiger" came back as "tigers", "olive" as "olives", "maple" once fused with "confirm" into "confirmable").
`tests/voice/test_approval_words.py` re-checks the distances and exclusions always, and re-runs a round trip on the
list when the models are cached.
"""

from __future__ import annotations

WORDS: tuple[str, ...] = (
    "anchor",
    "apple",
    "apricot",
    "bamboo",
    "basket",
    "beacon",
    "biscuit",
    "bridge",
    "button",
    "cabbage",
    "cactus",
    "candle",
    "carrot",
    "cave",
    "chair",
    "cherry",
    "chimney",
    "cinnamon",
    "cloud",
    "clover",
    "coconut",
    "compass",
    "cushion",
    "dagger",
    "desert",
    "diesel",
    "dinner",
    "dolphin",
    "donkey",
    "door",
    "dragon",
    "eagle",
    "earth",
    "engine",
    "fabric",
    "falcon",
    "feather",
    "ferret",
    "fish",
    "flame",
    "forest",
    "fork",
    "gadget",
    "galaxy",
    "garden",
    "glacier",
    "goblin",
    "grape",
    "guitar",
    "hammer",
    "hornet",
    "iceberg",
    "indigo",
    "insect",
    "iron",
    "island",
    "ivory",
    "jasmine",
    "jelly",
    "jigsaw",
    "jungle",
    "kayak",
    "kite",
    "lemon",
    "lemonade",
    "lizard",
    "lunch",
    "magnet",
    "mango",
    "marble",
    "mouse",
    "nail",
    "nectar",
    "noodle",
    "nurse",
    "oatmeal",
    "ocean",
    "office",
    "orange",
    "orbit",
    "oxygen",
    "oyster",
    "panda",
    "parcel",
    "pencil",
    "pepper",
    "pickle",
    "pillow",
    "pirate",
    "pocket",
    "pretzel",
    "pumpkin",
    "puzzle",
    "queen",
    "rabbit",
    "radish",
    "sailor",
    "sandwich",
    "scarf",
    "shovel",
    "shrimp",
    "silver",
    "sofa",
    "sparrow",
    "spider",
    "spoon",
    "sticker",
    "stone",
    "sunset",
    "tent",
    "thunder",
    "toad",
    "tractor",
    "tree",
    "trophy",
    "trumpet",
    "tunnel",
    "turtle",
    "umbrella",
    "unicorn",
    "valley",
    "vanilla",
    "velvet",
    "vulture",
    "walnut",
    "wheel",
    "whisper",
    "wolf",
)

# Another SPELLING the recogniser writes for the same spoken code word.
# "confirm jasmine anchor", said clearly, was written "Confirm Jasmine Anker." and refused as a mismatch (p06). An entry is the same sound, not a near word: it is not a list word, not a common English word, it stands for
# exactly one list word, and it is at least 3 edits from every OTHER list word (tests/voice/test_approval_words.py), so
# it cannot stand for a different code. It counts only for a word of the live code (agent/voice_approval.py `_fold`);
# the comparison after folding is still exact. Measured, not guessed: only a spelling
# that a recogniser really wrote for the word, said clearly, goes in here. Near words ("great" for "grape") never do.
SOUND_ALIKE: dict[str, str] = {
    "anker": "anchor",
}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def min_distance(words: tuple[str, ...] = WORDS) -> int:
    return min(edit_distance(a, b) for i, a in enumerate(words) for b in words[i + 1 :])
