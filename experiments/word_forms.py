"""Which words count as another grammatical form of a given word.

Used by one design only (`Gate.word_forms`), to let the operated model overrule the untouched one on
endings and small words, where grammar mistakes live. It is a list of English function words and a
spelling rule. It contains no learner mistakes.
"""

from __future__ import annotations

import torch
from torch import Tensor
from whisper.tokenizer import Tokenizer

FUNCTION_WORDS = frozenset(
    """a an the this that these those some any much many i you he she it we they me him her us them
    my your his its our their to of in on at by for from with about into over under after before
    during through as than and or but if so is are was were am be been being do does did have has
    had will would can could should may might must not no there""".split()
)
LONGEST_ENDING = 3


class WordForms:
    def __init__(self, tokenizer: Tokenizer, vocabulary: int) -> None:
        self._eot = tokenizer.eot
        self._vocabulary = vocabulary
        text = [tokenizer.decode([token]) for token in range(tokenizer.eot)]
        self._word = [t.strip().lower() for t in text]
        self._small = [w in FUNCTION_WORDS and t.startswith(" ") for w, t in zip(self._word, text)]
        # No leading space: the token continues a word.
        self._ending = [t.isalpha() and len(t) <= LONGEST_ENDING for t in text]
        self._rows: dict[int, Tensor] = {}

    def alternatives(self, token: int) -> Tensor:
        """A mask over the vocabulary: True where a token is another form of `token`."""
        if token not in self._rows:
            row = torch.zeros(self._vocabulary, dtype=torch.bool)
            if token < self._eot:
                row[: self._eot] = torch.tensor([self._related(token, t) for t in range(self._eot)])
            else:  # the sentence is about to end: only a word ending may still be added
                row[: self._eot] = torch.tensor(self._ending)
            self._rows[token] = row
        return self._rows[token]

    def _related(self, a: int, b: int) -> bool:
        if self._small[a] or self._small[b] or self._ending[a] or self._ending[b]:
            return True
        shorter, longer = sorted((self._word[a], self._word[b]), key=len)
        stem = max(2, len(shorter) - 1)
        same_stem = len(shorter) >= 2 and shorter[:stem] == longer[:stem]
        return same_stem and len(longer) - len(shorter) <= 3
