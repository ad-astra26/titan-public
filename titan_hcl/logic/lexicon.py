"""The one place that knows whether something is an English word, what kinds of word it can be, and where it
fits.
"""
from __future__ import annotations

import gzip
import os
from functools import lru_cache

_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lexicon_en.txt.gz")
_NAME = {"n": "noun", "v": "verb", "a": "adjective", "r": "adverb"}
_LETTER = {v: k for k, v in _NAME.items()}

_CLOSED = {w: kind for kind, words in {
    "pronoun": "i you we they he she it me us them him my your our their his her its mine yours ours theirs myself yourself "
               "himself herself itself ourselves themselves something nothing everything anything someone anyone everyone nobody "
               "others who whom whose which what that this these those",
    "determiner": "the a an some any each every no all both many much few several another other such own",
    "preposition": "about at after against among around before behind below beneath beside between beyond by during for from in "
                   "inside into near of off on onto out outside over past through to toward towards under until up upon with "
                   "within without like as than since down",
    "conjunction": "and or but nor so yet because if although though while unless whether when where why how",
    "auxiliary": "am is are was were be been being have has had having do does did done doing can could may might must shall "
                 "should will would cannot don't didn't doesn't isn't aren't wasn't weren't can't couldn't won't wouldn't "
                 "shouldn't haven't hasn't i'm you're we're they're he's she's it's that's here's there's what's let's i'll "
                 "you'll we'll i've you've we've i'd",
    "interjection": "hello yes okay oh wow hey please thanks sorry hmm ah",
    "adverb": "not here there now then very always never often also maybe perhaps together too again just still even only away "
              "back",
    "numeral": "one two three four five six seven eight nine ten",
}.items() for w in words.split()}

# How a form is led back to its base, per kind: (ending, replacement).
_ENDINGS = {
    "n": (("ies", "y"), ("ves", "f"), ("es", ""), ("s", "")),
    "v": (("ies", "y"), ("ied", "y"), ("es", "e"), ("es", ""), ("s", ""), ("ed", "e"), ("ed", ""), ("ing", "e"), ("ing", "")),
    "a": (("ier", "y"), ("iest", "y"), ("er", "e"), ("er", ""), ("est", "e"), ("est", "")),
    "r": (),
}
# "tired" and "feeling" live on their own; "telling" and "made" are only forms of "tell" and "make": it takes this many tagged
# uses, and this share of the verb's own.
_LIVES_ON_ITS_OWN = 4
_LIVES_ON_ITS_OWN_SHARE = 0.05
# WordNet's texts say "a kind of" far more often than "be kind". A being that says how it feels means the other one.
_MEANT = {"kind": "adjective"}
# A word "can be" a kind when at least this share of its use is that kind ("glow" can be a noun, "try" cannot).
_REAL_SHARE = 0.1


@lru_cache(maxsize=1)
def _list() -> bytes:
    with gzip.open(_FILE, "rb") as f:
        return b"\n" + f.read()


@lru_cache(maxsize=1)
def _relatives() -> dict:
    with gzip.open(os.path.join(os.path.dirname(_FILE), "relatives_en.txt.gz"), "rt", encoding="ascii") as f:
        return {word: rest for word, _, rest in (line.rstrip("\n").partition("\t") for line in f)}


def close(word: str) -> frozenset:
    """The words that mean nearly the same, true in both directions: `quiet` → silent, still, …"""
    return frozenset(_relatives().get(_clean(word), "").partition("\t")[0].split())


def opposite(word: str) -> frozenset:
    return frozenset(_relatives().get(_clean(word), "").partition("\t")[2].split())


@lru_cache(maxsize=1)
def _explained() -> dict:
    with gzip.open(os.path.join(os.path.dirname(_FILE), "explanations_en.txt.gz"), "rt", encoding="utf-8") as f:
        return {tuple(line.split("\t", 2)[:2]): line.rstrip("\n").split("\t", 2)[2] for line in f}


def explanations(word: str, kind: str) -> tuple:
    """What the dictionary says this word means as this kind, the most used meaning first."""
    text = _explained().get((_clean(word), _LETTER.get(kind)))
    return tuple(text.split("|")) if text else ()


def forms_of(word: str) -> tuple:
    """The word as it stands, and the words it may be a form of: "makes" → makes, make."""
    word = _clean(word)
    return (word, *(b for b in (_base(word, letter) for letter in "nva") if b))


@lru_cache(maxsize=4096)
def _entry(word: str) -> tuple:
    """({kind letter: (count, mark)}, {kind letter: base}) as the list has it."""
    kinds, forms = {}, {}
    if len(word) > 1 and word.isascii() and word.replace("-", "").isalpha():     # a letter is no word ("i", "a" are above)
        data = _list()
        at = data.find(b"\n" + word.encode() + b"\t")
        if at >= 0:
            start = at + len(word) + 2
            for part in data[start:data.index(b"\n", start)].decode().split():
                if part[0] == "=":
                    forms[part[1]] = part[3:]
                else:
                    kinds[part[0]] = (int(part[1:].rstrip("spt")), part[-1] if part[-1] in "spt" else "")
    return kinds, forms


def _base(word: str, letter: str) -> str | None:
    if letter in _entry(word)[1]:
        return _entry(word)[1][letter]
    for ending, instead in _ENDINGS[letter]:
        if word.endswith(ending) and len(word) > len(ending) + 1:
            stem = word[:-len(ending)] + instead
            if letter in _entry(stem)[0]:
                return stem
            if not instead and ending in ("ed", "ing", "er", "est") and stem[-1:] == stem[-2:-1] and letter in _entry(stem[:-1])[0]:
                return stem[:-1]
    return None


def _clean(word: str) -> str:
    return str(word or "").strip().lower().replace("\u2019", "'")


@lru_cache(maxsize=4096)
def kind_of(word: str) -> str | None:
    """The kind this word mostly is, or None when it is no word at all."""
    word = _clean(word)
    if word in _CLOSED or word in _MEANT:
        return _CLOSED.get(word) or _MEANT[word]
    kinds = {k: c for k, (c, _) in _entry(word)[0].items()}
    verb = _entry(word)[1].get("v") or (_base(word, "v") if "v" not in kinds else None)   # "felt" is a cloth, and mostly "feel"
    if kinds:
        best = max(sorted(kinds), key=lambda k: kinds[k])
        if verb:
            of_verb = _entry(verb)[0]["v"][0]
            if kinds[best] < of_verb and kinds[best] < max(_LIVES_ON_ITS_OWN, _LIVES_ON_ITS_OWN_SHARE * of_verb):
                return "verb_form"
        return _NAME[best]
    if verb:
        noun = _base(word, "n")
        if noun is None or _entry(verb)[0]["v"][0] > _entry(noun)[0]["n"][0]:
            return "verb_form"
    for letter in "na":
        if _base(word, letter):
            return _NAME[letter]
    return None


def is_closed(word: str) -> bool:
    """A word that holds sentences together ("the", "with") and that nothing else may replace."""
    return _clean(word) in _CLOSED


def is_word(word: str) -> bool:
    return kind_of(word) is not None


@lru_cache(maxsize=4096)
def can_be(word: str, kind: str) -> bool:
    """May this word be used as this kind? One word can be several: "glow" is a verb and a noun."""
    word = _clean(word)
    if word in _CLOSED:
        return _CLOSED[word] == kind
    kinds = _entry(word)[0]
    letter = _LETTER.get(kind)
    if letter in kinds:
        return kind_of(word) == kind or kinds[letter][0] + 1 >= _REAL_SHARE * sum(c for c, _ in kinds.values())
    return kind_of(word) == kind


def kind_for(word: str, wanted: str | None = None) -> str | None:
    """The kind to store a word under: the one the caller names, if the word can be that, else the one it mostly is."""
    return wanted if wanted and can_be(word, wanted) else kind_of(word)


def fits(word: str, kind: str, before_a_noun: bool = False) -> bool:
    """Does the sentence stay whole with this word in a place for that kind? (What kind it is, is asked elsewhere.)"""
    kinds, _ = _entry(_clean(word))
    if kind == "verb":
        return kinds.get("v", (0, ""))[1] == "s"
    if kind == "adjective":
        return kinds.get("a", (0, ""))[1] != ("p" if before_a_noun else "t")
    if kind == "noun":
        return "n" in kinds
    return True
