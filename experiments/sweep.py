"""Try many designs on calibration clips, then run only the promising ones on the test clips."""

from __future__ import annotations

from collections.abc import Mapping

from verbatim_whisper.metrics import Rates

from .decoding import Design
from .workbench import Workbench, save, show


def pareto(rates: Mapping[str, Rates]) -> list[str]:
    """Names no other design beats on mistakes kept, mistakes invented and words wrong at once."""

    def beats(a: Rates, b: Rates) -> bool:
        x = (-a.kept, a.invented, a.word_errors)
        y = (-b.kept, b.invented, b.word_errors)
        return x != y and all(i <= j for i, j in zip(x, y))

    return [n for n, r in rates.items() if not any(beats(other, r) for other in rates.values())]


def sweep(
    bench: Workbench,
    name: str,
    designs: Mapping[str, Design],
    controls: Mapping[str, Design] | None = None,
) -> None:
    """Score designs on calibration, and the unbeaten ones on test. Controls always run on both."""
    controls = controls or {}
    calibration = bench.clips("practice", split="calibration")
    test = bench.clips("practice", split="test")

    print("calibration")
    tried: dict[str, Rates] = {}
    for label, design in {**designs, **controls}.items():
        tried[label] = bench.score(calibration, design).rates()
        show(label, tried[label])

    chosen = [*pareto({label: tried[label] for label in designs}), *controls]
    print("test")
    results: dict[str, dict[str, Rates]] = {}
    for label, design in {"untouched": Design(), **designs, **controls}.items():
        if label == "untouched" or label in chosen:
            rates = bench.score(test, design).rates()
            show(label, rates)
            results[label] = {"test": rates}
        if label in tried:
            results.setdefault(label, {})["calibration"] = tried[label]
        save(name, results)
