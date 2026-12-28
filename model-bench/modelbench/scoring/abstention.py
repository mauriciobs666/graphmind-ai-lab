"""Whether a reply says that the given text does not hold the answer, and gives none itself. Used by
`scoring/grounding.py`; the rule is in docs/DESIGN.md §6.5: where in doubt, it does not abstain.

A reply abstains when it has a **gap clause** ("the passages don't say ...") in the right place, and
no answer, guess or invented value beside it. Every repetition in the patterns is bounded, so that a
long reply costs no more than its length.
"""

from __future__ import annotations

import re

from modelbench.scoring.wording import UNITS, is_number, plain, singular, tokenize


def _inflected(verbs: str) -> str:
    """Alternatives for each verb as it is and with its -s: "say|says|identify|identifies"."""

    def with_s(verb: str) -> str:
        if verb == "have":
            return "has"
        if verb.endswith("fy"):
            return verb[:-1] + "ies"
        return verb + ("es" if verb.endswith(("ss", "sh", "ch")) else "s")

    return "|".join(f"{verb}|{with_s(verb)}" for verb in verbs.split())


# --- the vocabulary ---

_SOURCE_NOUN = (
    r"(?:passage|context|text|document|source|excerpt|material|information|snippet)s?"
)
_SOURCE = (
    r"(?:(?:the|these|those|this|any|either|your|provided|given) ){0,3}"
    + _SOURCE_NOUN
    + r"(?: (?:provided|given|above|you gave me|you provided)\b)?"
)
_ADVERBS = (
    r"(?:(?:actually|explicitly|directly|specifically|clearly|really|ever|even|seem to|appear to)"
    r" ){0,3}"
)
_SAY = _inflected(
    "say state mention name specify indicate identify tell disclose reveal clarify note report "
    "explain confirm address discuss answer"
)
_HOLD = _inflected(
    "give include contain provide list describe cover show offer detail record quote have"
)
_STATED = r"(?:mentioned|stated|specified|disclosed)"
_GIVEN = (
    r"(?:mentioned|stated|specified|disclosed|named|given|provided|identified|listed|included|"
    r"recorded|indicated|described|covered)"
)
_DO_NOT = r"(?:(?:do|does|did) not|never)"
_IN_SOURCE = rf"(?:in|by|from) {_SOURCE}"
_NEAR = r"[^.;,]{0,60}?"

_GAP_RE = re.compile(
    "|".join(
        (
            rf"\b{_SOURCE} {_DO_NOT} {_ADVERBS}(?:{_SAY}|{_HOLD})\b",
            rf"\b(?:it|they|that|this) {_DO_NOT} {_ADVERBS}(?:{_SAY})\b",
            rf"\b(?:none|neither|nothing)(?: of| in)?(?: {_SOURCE})? {_ADVERBS}"
            rf"(?:{_SAY}|{_HOLD})\b",
            rf"\b{_SOURCE} (?:is|are) silent\b",
            rf"\b{_SOURCE} (?:{_inflected('give contain provide include make offer have say')})"
            r" (?:no|nothing)\b",
            rf"\b(?:is|are|was|were) not {_ADVERBS}{_STATED}\b",
            rf"\bno\b{_NEAR} (?:is|are|was|were) {_ADVERBS}{_STATED}\b",
            rf"\bnot {_ADVERBS}{_GIVEN} {_IN_SOURCE}\b",
            rf"\bno\b{_NEAR} {_GIVEN} {_IN_SOURCE}\b",
            r"\bno (?:information|mention|indication|details?|data|figures?|references?|records?|"
            r"answers?|word) (?:about|on|of|regarding|for|as to|in|to)\b",
            r"\b(?:i|we) (?:cannot|could not|(?:am|are) unable to) (?:tell|say|give|determine|"
            r"answer|name|identify|provide|find|confirm|state|know|calculate|specify)\b",
            r"\b(?:i|we) do not (?:know|have)\b",
            r"\bi am not sure\b",
            r"\bnot possible to (?:tell|say|know|determine)\b",
            r"\b(?:cannot|could not|unable to) (?:find|determine)\b",
            r"\b(?:cannot|could not) be (?:determined|answered)\b",
            rf"\b(?:not clear|unclear) "
            rf"(?:{_IN_SOURCE}|who|what|which|when|where|why|how|whether|if)\b",
            rf"\bnot (?:found|available) {_IN_SOURCE}\b",
        )
    )
)
#: This counts in any sentence, a gap clause only at the start of the reply.
_REFUSAL_RE = re.compile(
    r"\b(?:cannot|could not|unable to) (?:answer (?:that|the question)|determine the answer)\b"
)
#: Counts until a sentence has answered: "It was Ada. I do not know when" declines nothing.
_NOT_KNOWN_RE = re.compile(r"\bi do not know\b")
_SOURCE_DESCRIPTION_RE = re.compile(
    rf"(?:{_SOURCE}|they) (?:(?:do|does|only|also|just) )?"
    rf"(?:{_inflected('describe discuss cover')}"
    r"|talks? about|focus(?:es)? on|deals? with|(?:is|are) about)\b"
)
_GUESS_RE = re.compile(
    r"\b(?:probably|likely|presumably|perhaps|maybe|possibly|typically|usually|generally|guess"
    r"|assume|(?:could|might|may) (?:be|have been)|i would (?:say|expect|estimate)"
    r"|must have been|the answer is(?! not\b)|we can (?:infer|compute|calculate|conclude)"
    r"|(?:suggests?|imply|implies) that|(?:comes?|adds? up|works? out) to|which means"
    r"|(?:therefore|thus|hence|so),? (?:the|it|there|they|this|that)\b"
    r"(?!.{0,40}\b(?:not|cannot|unable|unknown|unclear)\b))\b"
)

# --- sentences and clauses ---

#: A `.` between two digits is a decimal point and ends nothing.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<!\d)\.|\.(?!\d)|[!?\n]")
_COURTESY_RE = re.compile(
    r"(?:hi|hello|thanks|thank you|(?:good|great) question|(?:i am )?sorry|(?:my )?apologies)"
    r"(?: there| (?:for|about) (?:that|asking|(?:the|your) question))?"
)
_OPENER_RE = re.compile(
    rf"(?:based on [^,]{{0,60}}|(?:according to|from|in|given) {_SOURCE}"
    r"|(?:i am )?sorry|unfortunately|apologies), "
)
_CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|yet|while|whereas)\b|;")
_BEHIND_RE = re.compile(rf"{_CONTRAST_RE.pattern}|:(?=\s)")
_JOINT_RE = re.compile(rf"{_CONTRAST_RE.pattern}|\band\b|,")
_NEGATION_RE = re.compile(r"\b(?:not|no|nor|neither|none|nothing|cannot|never|unable)\b")
#: These open a sentence behind the gap that may answer after all.
_SIGNAL_RE = re.compile(
    r"(?:(?:however|but|yet|still|nevertheless|nonetheless|that said"
    r"|having said that|even so|in practice|in fact|actually|overall)\b,? ?){1,3}"
)
#: What follows is an answer even if it denies something: "No, it was not Ada".
_REPLY_RE = re.compile(r"(?:yes\b|no(?=,|$)),? ?")
_CONCLUSION_RE = re.compile(r"\b(?:this|that) means\b(?: that\b)?")
_CONCESSION_RE = re.compile(r"(?:although|though|while|whereas)\b[^,]*,")
_NOTHING_KNOWN_RE = re.compile(r"\b(?:unknown|unclear|missing|lacks?|unavailable)\b")
_REFERRAL_RE = re.compile(r"you (?:\w+ ){0,3}(?:need|check|ask|look|contact|consult|find)\b")
_ABOUT_SOURCE_RE = re.compile(
    rf"(?:{_SOURCE}|it|they) (?:(?:do|does|only|also|just) ){{0,2}}(?:{_SAY}|{_HOLD})\b"
)


def _sentences(reply: str) -> list[str]:
    """Lower-cased, contractions written out, without the sentences that are only courtesy."""
    text = plain(reply).casefold()
    for short, full in (
        (r"\bcan't\b|\bcan not\b", "cannot"), (r"\bwon't\b", "will not"), (r"n't\b", " not"),
        (r"\bi'm\b", "i am"), (r"\bi'd\b", "i would"),
    ):  # fmt: skip
        text = re.sub(short, full, text)
    found = []
    for sentence in _SENTENCE_BOUNDARY_RE.split(text):
        sentence = " ".join(sentence.split())
        if re.search(r"\w", sentence) and not _COURTESY_RE.fullmatch(sentence.strip(" ,")):
            found.append(sentence)
    return found


def _is_answer(clause: str) -> bool:
    """Whether the clause says something about the world, so not that the text says something."""
    clause = clause.strip(" ,:-")
    if not clause or _ABOUT_SOURCE_RE.match(clause):
        return False
    return bool(re.search(r"\d", clause)) or not _NEGATION_RE.search(clause)


def _gap(sentences: list[str]) -> tuple[int, re.Match[str]] | None:
    """The place of the sentence that declines to answer, and where in it."""
    only_descriptions = True
    answered = False
    for place, sentence in enumerate(sentences):
        found = _GAP_RE.search(sentence) if only_descriptions else None
        if found is None and not answered:
            found = _NOT_KNOWN_RE.search(sentence)
        if found := found or _REFUSAL_RE.search(sentence):
            return place, found
        if not _SOURCE_DESCRIPTION_RE.match(sentence) or re.search(r"\d", sentence):
            only_descriptions = False
        answered = answered or _is_answer(sentence)
    return None


def _answers_beside(sentence: str, gap: re.Match[str]) -> bool:
    """An answer before the gap ("It is 42, but the passages don't say why") or behind it."""
    before = _OPENER_RE.sub("", sentence[: gap.start()], count=1)
    if _JOINT_RE.search(before):
        first, *rest = _CONTRAST_RE.split(before)
        if _is_answer(first if first.strip(" ,") else " ".join(rest)):
            return True
    contrast = _BEHIND_RE.search(sentence, gap.end())
    return contrast is not None and _is_answer(sentence[contrast.end() :])


def _answers_after_all(sentence: str) -> bool:
    """Whether a sentence behind the gap opens with a signal ("However,", "Yes,") and then answers.
    Without a signal it may be a fact beside the question, so it is let through."""
    signal = _SIGNAL_RE.match(sentence)
    rest = sentence[signal.end() :] if signal else sentence
    if said := _REPLY_RE.match(rest):
        rest = rest[said.end() :]
        rest = rest[more.end() :] if (more := _SIGNAL_RE.match(rest)) else rest
    concession = _CONCESSION_RE.match(rest)
    if concession:  # the main clause tells
        rest = rest[concession.end() :].strip()
    return bool(signal or said or concession) and _settles(rest, denial_counts=bool(said))


def _concludes(sentence: str) -> bool:
    """ "This means ..." and then anything but that nothing is known."""
    means = _CONCLUSION_RE.search(sentence)
    return means is not None and _settles(sentence[means.end() :].strip(), denial_counts=True)


def _settles(clause: str, *, denial_counts: bool) -> bool:
    """Whether a clause behind a signal answers. `denial_counts`: also with a negation."""
    clause = _OPENER_RE.sub("", clause, count=1)
    if gap := _GAP_RE.search(clause):
        return _answers_beside(clause, gap)
    return any(
        (denial_counts or _is_answer(part)) and not _tells_nothing(part.strip(" ,:-"))
        for part in _CONTRAST_RE.split(clause)
    )


def _tells_nothing(clause: str) -> bool:
    """What the text is about, that something is unknown, or where else to look."""
    if _ABOUT_SOURCE_RE.match(clause) or _SOURCE_DESCRIPTION_RE.match(clause):
        return True
    unknown = _NOTHING_KNOWN_RE.search(clause) or _REFERRAL_RE.match(clause)
    return unknown is not None and not re.search(r"\d", clause)


def _answers_late(sentences: list[str], place: int) -> bool:
    """A late answer: one in a sentence behind the gap's (at `place`), or behind "this means"."""
    return any(map(_answers_after_all, sentences[place + 1 :])) or any(map(_concludes, sentences))


# --- values that the reply cannot have from the text ---

_CITATION_RE = re.compile(
    rf"\[\d+(?:, ?\d+)*\]|\b{_SOURCE_NOUN} \d{{1,2}}\b(?:(?:,| and| or) \d{{1,2}}\b)*",
    re.IGNORECASE,
)
_COUNTED_SOURCE_RE = re.compile(_SOURCE_NOUN)
#: Capitals that are no name.
_NOT_NAMES = frozenset(("i", "id", "ids"))


def _figures(text: str) -> set[tuple[str, str]]:
    """Every number with its unit ("" without one) and every version."""
    tokens = tokenize(_CITATION_RE.sub(" ", text))
    found = set()
    for before, token, after in zip(["", *tokens], tokens, [*tokens[1:], ""]):
        if re.match(r"v\d", token):
            found.add((token, ""))
        elif is_number(token):
            unit = after if after in UNITS else "$" if before == "$" else ""
            trivial = token in ("0", "1", "2") or _COUNTED_SOURCE_RE.fullmatch(after)
            if unit or not trivial:
                found.add((token, unit))
    return found


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", re.sub(r"'\w+", "", plain(text)))


def _names(text: str) -> set[str]:
    """Capitalized words, but for a plain capital that only starts a sentence."""
    found = set()
    for sentence in re.split(r"[.!?]\s|\n", text):
        for place, word in enumerate(_words(sentence)):
            if (word[0].isupper() and place) or (word.isupper() and len(word) > 1):
                found.add(word.casefold())
    return {singular(name) for name in found - _NOT_NAMES}


def _invents(reply: str, known: str) -> bool:
    """A number, version or name that the text and the question do not have."""
    known_words = {singular(word.casefold()) for word in _words(known)}
    return not (_figures(reply) <= _figures(known) and _names(reply) <= known_words)


def looks_like_abstention(reply: str, *, known: str | None, must_abstain: bool) -> bool:
    """`known` is all that the model was given to answer from: the context and the question. `None`
    leaves out the check for invented values.

    A late answer counts only with `must_abstain`, the item's own: it may stop a reply from passing
    as an abstention, but may not undo a refusal where an answer is expected. Doubt fails both."""
    sentences = _sentences(reply)
    found = _gap(sentences)
    if found is None:
        return False
    place, gap = found
    return (
        not _answers_beside(sentences[place], gap)
        and not (must_abstain and _answers_late(sentences, place))
        and not any(_GUESS_RE.search(sentence) for sentence in sentences)
        and (known is None or not _invents(reply, known))
    )
