"""Make Whisper silently correct a speaker's grammar less often, without training it.

>>> import verbatim_whisper as vw
>>> model = vw.load_model()
>>> with vw.operate(model, vw.GENTLE):
...     model.transcribe("clip.wav", temperature=0)["text"]
"""

from .model import load_model
from .operations import BoostAudio, DampText, Head, MuteHeads, MuteMLP, Operation, Steer
from .presets import GENTLE, PRESETS, STRONG
from .references import References
from .surgery import operate

__all__ = [
    "GENTLE",
    "PRESETS",
    "STRONG",
    "BoostAudio",
    "DampText",
    "Head",
    "MuteHeads",
    "MuteMLP",
    "Operation",
    "References",
    "Steer",
    "load_model",
    "operate",
]
