"""A tiny local-only repository for the AC-8 real run: two functions and a call, enough for one real Joern parse."""


def helper(x):
    return x + 1


def handler(value):
    return helper(value) * 2
