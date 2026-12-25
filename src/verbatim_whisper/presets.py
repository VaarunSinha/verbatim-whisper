"""Combinations that were tested as a whole. Scores are in docs/REPORT.md."""

from .operations import BoostAudio, MuteMLP, Operation, Steer

GENTLE: tuple[Operation, ...] = (MuteMLP(9), BoostAudio(1.5, from_layer=6))
STRONG: tuple[Operation, ...] = (MuteMLP(9), BoostAudio(1.75, from_layer=6), Steer(7, 2.0))

PRESETS = {"gentle": GENTLE, "strong": STRONG}
