<p align="center">
  <img src="docs/banner.png" alt="verbatim-whisper: you say 'Yesterday I walk to the office', Whisper writes 'walked', after surgery it writes 'walk'." width="100%">
</p>

# verbatim-whisper

**Whisper fixes your grammar without telling you. This makes it do that less, with no training.**

_Built for [Praktika.ai](https://praktika.ai) as a fun contribution. An independent project, not affiliated with Praktika._

| Spoken | Whisper `small.en` | After surgery |
|---|---|---|
| Yesterday I **walk** to the office. | Yesterday I **walked** to the office. | Yesterday I **walk** to the office. |
| He **arrive** early yesterday. | He **arrived** early yesterday. | He **arrive** early yesterday. |
| It depends **of** the weather. | It depends **on** the weather. | It depends **of** the weather. |

<sub>Real outputs from practice clips in computer voices, picked to show the effect. It does not always work: see the numbers below.</sub>

**[Watch the 59-second demo](https://github.com/VaarunSinha/say-what/blob/main/docs/demo.mp4)**: the game this was built for, and how the surgery works.

For captions, a silent correction is a favour. For a language tutor, it deletes the mistake the learner
needs to hear about. This project switches off one block of Whisper's decoder and turns up its attention to the
audio while it runs. No weights change, and it adds no measurable delay.

## Result

On 240 sentences by real English learners that no design had seen (960 clips, computer voices):

| | Plain Whisper | After surgery | Limit |
|---|---|---|---|
| Mistakes silently fixed | 6.0% | **3.8%** | 5% or less |
| Correct sentences given a mistake | 0.6% | 0.6% | 2% or less |
| Words wrong | 4.4% | 5.3% | 5.4% or less |
| Mistakes kept as spoken | 82.5% | 82.1% (**misses**) | 82.5% or more |
| Time per clip | 345 ms | 340 ms | + 300 ms or less |

**What this means.** Silent corrections fell by over a third, and that is unlikely to be chance (95% interval for the
drop: 0.8 to 4.0 points). But the transcript is not more faithful overall. Of the 29 mistakes plain Whisper corrected, 8 are
now written as spoken and 5 are garbled. Elsewhere, 16 mistakes that plain Whisper had right are now garbled, and total
word errors rose by about a point. The design meets four of the five
[limits set in advance](docs/RULES.md) and misses "keep at least as many mistakes as plain Whisper" by 2 clips in 480.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/tradeoff-dark.svg">
  <img src="results/tradeoff-light.svg" alt="Scatter plot of silently fixed mistakes against wrong words. Plain Whisper is at 7.7% and 4.9%. The chosen design is at 3.3% and 5.5%, inside both limits.">
</picture>

<sub>Every design tried on 600 learner practice clips. Practice scores are optimistic, so the table above is the one to quote.</sub>

## Quick start

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org). The first run downloads Whisper `small.en` (about 460 MB).

```bash
pip install .
```

Compare plain and operated Whisper on your own recording:

```bash
verbatim-whisper recording.wav
```

Or use it in code:

```python
import verbatim_whisper as vw

model = vw.load_model()
with vw.operate(model, vw.GENTLE):
    text = model.transcribe("recording.wav", temperature=0)["text"]
# outside the block, the model is plain Whisper again
```

## How it works

Whisper's decoder listens to the audio and, at the same time, guesses likely text from the words it has
already written. When a sound is faint, like the "-ed" in "walked", the guess wins.

```mermaid
flowchart LR
    A[Audio] --> E[Encoder]
    E --> C
    W[Words so far] --> S
    subgraph D[Each decoder layer]
        S[Attention to text] --> C[Attention to audio<br/><b>× 1.5 in layers 6–11</b>] --> M[MLP<br/><b>muted in layer 9</b>]
    end
    M --> N[Next word]
```

- **Boost the audio.** Attention to the audio counts 1.5 times as much in the upper half of the decoder.
- **Mute one MLP.** Its output is replaced by its average over calibration speech, so it stops reacting to
  context.

Operations are small objects that can be combined, so trying your own takes one line:

```python
with vw.operate(model, [vw.BoostAudio(1.3, from_layer=4), vw.MuteMLP(7)]):
    ...
```

## What did not work

- **There is no single grammar layer.** Muting layer 6 or 7 instead of 9 works about as well.
- **Whisper does not clearly "hear the mistake, then overwrite it".** That pattern was nearly as common when the
  speaker was right.
- **Pushing harder backfires.** Stronger settings correct less but garble more.
- **Subtracting the language habit** gave the fewest corrections of any single method, and the most wrong words.

The [experiment log](docs/EXPERIMENTS.md) covers all 18 rounds, including the failures. The
[report](docs/REPORT.md) has the methods, controls and confidence intervals.

## Limits

- Every clip is a computer voice. Real speakers and learner accents are untested.
- Surgery sometimes drops capitals or the final full stop, and now and then a word.
- Only `small.en` was tested. A larger Whisper needs its own search.
- The settings were tuned partly on data licensed for non-commercial research. The code is MIT, but check that
  licence before using these exact settings in a product.
- The project's target changed once, after a first test failed. The [rules](docs/RULES.md) say when and how.

## Reproduce the results

Building the audio needs a Mac, for its `say` voices. Follow [`data/README.md`](data/README.md), then run any of these:

```bash
pip install -e ".[dev]"
```

| Command | What it measures |
|---|---|
| `python -m experiments.prior_subtraction` | subtracting the language habit |
| `python -m experiments.attention` | attention to text and to audio |
| `python -m experiments.ablation` | muting heads and MLPs, with random controls |
| `python -m experiments.steering` | steering, with random controls |
| `python -m experiments.combined stacks` | combinations on the practice sets |
| `python -m experiments.combined controls` | the final stack with parts removed |
| `python -m experiments.combined final` | the final sets |
| `python -m experiments.latency` | speed |
| `python -m experiments.chart` | the chart above |

The tests need no model and take seconds:

```bash
pytest
```

## Layout

```text
src/verbatim_whisper/   the package: operations, presets, metrics, command line
experiments/            one file per method, on a shared harness
data/                   sentence pairs, and scripts that rebuild the audio
results/                scores and charts, numbers only
docs/                   report, experiment log, pass rules
tests/                  run without the model
```

## Related

Built for [**Say What?**](https://github.com/VaarunSinha/say-what), a voice game where mistakes in your English are the point.

## Credits

Learner sentences are from the Write & Improve corpus (Yannakoudakis, Andersen, Geranpayeh, Briscoe and Nicholls, 2018,
*Applied Measurement in Education* 31(3), 251–267). None are in this repository. Built on
[OpenAI Whisper](https://github.com/openai/whisper). Code under the [MIT licence](LICENSE).
