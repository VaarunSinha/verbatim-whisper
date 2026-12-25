"""Turn down attention to the text so far, and turn up attention to the audio, separately.

Run it with

    python -m experiments.attention
"""

from verbatim_whisper import BoostAudio, DampText

from .decoding import Design
from .sweep import sweep
from .workbench import Workbench

LAYERS = {"all layers": 0, "layers 6-11": 6}

if __name__ == "__main__":
    designs = {}
    for where, first in LAYERS.items():
        for factor in (0.9, 0.75, 0.5):
            designs[f"text x{factor}, {where}"] = Design((DampText(factor, first),))
        for factor in (1.25, 1.5, 2.0):
            designs[f"audio x{factor}, {where}"] = Design((BoostAudio(factor, first),))
    sweep(Workbench(), "attention", designs)
