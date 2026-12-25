"""Subtract the decoder's language habit, measured by zeroing the audio features.

Run it with

    python -m experiments.prior_subtraction
"""

from .decoding import Design, SubtractPrior
from .sweep import sweep
from .workbench import Workbench

WEIGHTS = tuple(tenth / 10 for tenth in range(1, 11))

if __name__ == "__main__":
    textbook = {
        f"every token, {w}": Design(prior=SubtractPrior(w, every_token=True)) for w in WEIGHTS
    }
    words = {f"words only, {w}": Design(prior=SubtractPrior(w)) for w in WEIGHTS}
    sweep(Workbench(), "prior_subtraction", {**textbook, **words})
