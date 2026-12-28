"""`modelbench.scoring.wording`: which spellings of an expected text count, and when a match does
not (docs/plans/grounding-scorer-wordings-ml.md §1)."""

from __future__ import annotations

import pytest

from modelbench.scoring.wording import mentions, states, tokenize


@pytest.mark.parametrize(
    "key, reply",
    [
        # case, quotes, dashes, markup, possessive
        ("PostgreSQL", "It was **postgresql**."),
        ("30 minutes", "a 30\u2011minute timeout"),
        ("refresh-mutex", "a refresh mutex"),
        ("refresh-mutex", "a `refresh/mutex`"),
        ("Christmas", "Christmas\u2019s week"),
        # numbers
        ("4 retries", "four retries"),
        ("24 seconds", "twenty-four seconds"),
        ("24 seconds", "twenty four seconds"),
        ("20 desks", "twenty desks"),
        ("three batches", "3 batches"),
        ("42,000", "42000 writes"),
        ("3.5 days", "3.50 days"),
        ("3 days", "3.0 days"),
        ("0.5 days", ".5 days"),
        # versions
        ("v3.8", "version 3.8"),
        ("v3.8", "back on V3.8."),
        # units, attached or not
        ("180ms", "180 milliseconds"),
        ("2.1s", "2.1 seconds"),
        ("2.1s", "2.1 sec"),
        ("40 minutes", "40min"),
        ("2 hours", "2h"),
        ("2 hours", "a two-hour target"),
        ("2 hours", "2 hrs"),
        ("90 days", "a 90-day window"),
        ("6 weeks", "a 6-week lead"),
        ("6 months", "6-month"),
        ("6 years", "6-year"),
        ("3%", "3 percent"),
        ("$75,000", "75,000 dollars"),
        ("$1", "1 dollar"),
        # plurals
        ("4 retries", "4 retry attempts"),
        ("three batches", "each batch of 3, 3 batch runs"),
        ("2 boxes", "2 box"),
        ("6 engineers", "Six engineer seats"),
    ],
)
def test_another_spelling_counts(key, reply):
    assert states(key, reply)


@pytest.mark.parametrize(
    "key, reply",
    [
        ("4 retries", "4 attempts"),
        ("4 retries", "4 allowed retries"),
        ("4 retries", "retries: 4"),
        ("3%", "13%"),
        ("3%", "0.3%"),
        ("3%", "3.5%"),
        ("1,250", "11,250"),
        ("1,250", "1,2500"),
        ("250", "1,250"),
        ("5 days", ".5 days"),
        ("2 hours", "1/2 hours"),
        ("2 hours", "2 1/2 hours"),
        ("4 renewals", "twenty-four renewals"),
        ("v5.2", "v5.2.1"),
        ("v5.2", "v5.2b"),
        ("v5.2", "v5.20"),
        ("v5.2", "v15.2"),
        ("16", "p16"),
        ("16", "-16"),
        ("class", "clas"),
        ("status", "statu"),
        ("bus", "bu"),
    ],
)
def test_another_text_is_no_mention(key, reply):
    assert not mentions(key, reply)
    assert not states(key, reply)


@pytest.mark.parametrize(
    "key, reply",
    [
        # denied
        ("30 days", "It is not 30 days"),
        ("30 days", "It isn't 30 days"),
        ("30 days", "It is never 30 days"),
        ("30 days", "It is not exactly 30 days"),
        ("30 days", "It is never exactly 30 days"),
        ("PostgreSQL", "They chose not PostgreSQL but DynamoDB"),
        # part of a longer number
        ("4 renewals", "one hundred four renewals"),
        ("4 renewals", "one hundred and four renewals"),
        ("4 renewals", "two million four renewals"),
        ("5 renewals", "three point five renewals"),
        ("16", "16 thousand"),
        ("16", "16k"),
        ("16", "16m"),
        ("16", "16bn"),
        # another kind of quantity
        ("16", "$16"),
        ("16", "\u20ac16"),
        ("16", "\u00a316"),
        ("16", "16 dollars"),
        ("16", "16 days"),
        ("16", "16%"),
        # either end of a range
        ("2 hours", "1-2 hours"),
        ("2 hours", "1 \u2013 2 hours"),
        ("2 hours", "1 to 2 hours"),
        ("2 hours", "one or two hours"),
        ("2 hours", "between 1 and 2 hours"),
        ("16", "16-20 partitions"),
        ("16", "16 to 20 partitions"),
        ("16", "16 or 20 partitions"),
        ("16", "between 16 and 20 partitions"),
        ("2 hours", "from 1-2 hours"),
        # also with the same unit, noun or currency sign on both numbers
        ("2 hours", "2 hours to 3 hours"),
        ("2 hours", "1 hour to 2 hours"),
        ("3%", "3% or 5%"),
        ("5%", "3%-5%"),
        ("3%", "3%-5%"),
        ("3%", "between 3% and 5%"),
        ("$5", "$5 to $6"),
        ("$5", "$4-$5"),
        ("$5 million", "$4 million to $5 million"),
        ("16", "ten partitions or 16 partitions"),
        ("4 renewals", "4 renewals or 5 renewals"),
    ],
)
def test_a_mention_that_does_not_count(key, reply):
    assert mentions(key, reply)
    assert not states(key, reply)


@pytest.mark.parametrize(
    "key, reply",
    [
        # the near miss of each rule above
        ("30 days", "not less; 30 days"),
        ("4 renewals", "a hundred loans, four renewals"),
        ("16", "16 partitions"),
        ("16", "It has 16."),
        ("2 hours", "from 1 to 2 hours"),
        ("16", "from 16 to 20 partitions"),
        ("14", "of 3 and 14 inverters"),
        ("16", "16 and 20 partitions"),
        ("16", "ten loans or 16 partitions"),
        ("3%", "from 0.4% to 3%"),
        ("$5", "from $4 to $5"),
        ("3%", "3% and 5%"),
        ("30 days", "It is exactly 30 days"),
        ("$75,000", "$75,000"),
        ("30 days", "It is not 20 days. It is 30 days."),
        ("30 days", "It is 30 days, not 30 days and a half."),
        # the range is the key's own
        ("1-2 hours", "one or two hours, so 1-2 hours"),
    ],
)
def test_a_mention_that_counts(key, reply):
    assert states(key, reply)


def test_a_key_without_a_word_is_in_no_reply():
    assert not mentions("...", "anything") and not states("...", "anything")


def test_a_very_long_number_keeps_every_digit():
    long = "1234567890" * 5
    assert tokenize(long) == [long]
    assert not mentions(long[:-1] + "1", long)
