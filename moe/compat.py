"""Small stand-ins that keep the package working on Python 3.11."""

try:
    from itertools import batched  # Python 3.12+
except ImportError:
    from itertools import islice

    def batched(iterable, n):
        """Tuples of n items (the last may be shorter), like itertools.batched in Python 3.12."""
        if n < 1:
            raise ValueError("n must be at least one")
        iterator = iter(iterable)
        while group := tuple(islice(iterator, n)):
            yield group
