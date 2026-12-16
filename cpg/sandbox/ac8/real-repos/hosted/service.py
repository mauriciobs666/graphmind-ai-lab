"""A tiny hosted-default repository for the AC-8 real run."""


def total(items):
    return sum(items)


def report(items):
    return "total=%d" % total(items)
