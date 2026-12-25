# Can Whisper be stopped from correcting grammar without training it?

**Partly.** Turning off one block of the decoder and turning up its attention to the audio cut silent
corrections on unseen learner sentences from 6.0% to 3.8%, at no measurable cost in speed. It did not make the
transcript more faithful overall: it recovered some mistakes and garbled about as many others.

## The problem

Say "Yesterday I walk to the office" and Whisper may write "Yesterday I walked to the office". For
captions that is helpful. For a language tutor it deletes the one thing the tutor needs to hear.

Whisper's decoder does two things at once. It listens to the audio, and it predicts likely text from the
words it has already written. When a sound is faint, such as a final "s" or "ed", the second one wins.
The question was whether that habit can be weakened inside the model, with no training.

## Result

The model is Whisper `small.en`. The final test is 240 sentences by real learners that no design had been run
on, each spoken with and without its mistake, clean and in background chatter (960 clips).

| Design | Silently fixed | Kept | Invented | Words wrong | Limits missed |
|---|---|---|---|---|---|
| plain Whisper | 6.0% <sub>[3.8, 8.5]</sub> | 82.5% <sub>[78.8, 86.0]</sub> | 0.6% <sub>[0.0, 1.5]</sub> | 4.4% <sub>[3.5, 5.3]</sub> |  |
| **chosen design** | 3.8% <sub>[2.1, 5.8]</sub> | 82.1% <sub>[78.3, 85.6]</sub> | 0.6% <sub>[0.0, 1.5]</sub> | 5.3% <sub>[4.4, 6.3]</sub> | kept |
| strong + habit removal + word rule | 2.3% <sub>[0.8, 4.0]</sub> | 81.7% <sub>[77.9, 85.6]</sub> | 1.0% <sub>[0.2, 1.9]</sub> | 6.1% <sub>[5.1, 7.1]</sub> | kept, words wrong |

Change from plain Whisper, with 95% intervals: silently fixed −4.0 to −0.8 points, kept −2.7 to +1.9 points, words wrong +0.5 to +1.3 points.

- **Silent corrections fell, and that is unlikely to be chance.** The interval excludes zero.
- **Mistakes kept did not rise.** The design misses the rule "keep at least as many as plain Whisper" by 2
  clips in 480. By the [rules](RULES.md) it does not pass. The table below shows why.
- **Word errors rose by about a point.** That is inside the limit, but it is a real cost.
- **Practice looked better than the final test.** There the same design raised mistakes kept from 78.3% to
  82.0%. Designs picked for doing well on practice clips tend to do worse on new ones, which is why the
  final set exists.

Where each of the 480 spoken mistakes went:

| Plain Whisper | After surgery | Clips |
|---|---|---|
| silently fixed | **kept as spoken** | 8 |
| silently fixed | garbled | 5 |
| silently fixed | silently fixed | 16 |
| garbled | kept as spoken | 7 |
| garbled | silently fixed | 1 |
| garbled | garbled | 47 |
| kept as spoken | **garbled** | 16 |
| kept as spoken | silently fixed | 1 |
| kept as spoken | kept as spoken | 379 |

## What was tried

The full list is in the [experiment log](EXPERIMENTS.md). In short:

| Idea | What happened |
|---|---|
| **Subtract the language habit.** Run the decoder with silence in place of audio, and subtract what it predicts. | Fewest silent fixes at high strength, but word errors climb fast. |
| **Boost attention to the audio** (cross-attention output × 1.5) | One of the two best. The largest single contributor in the final stack. |
| **Dampen attention to earlier text** (self-attention) | Small effect. |
| **Mute attention heads** that favour correct grammar | Small effect with 16 heads. Muting 4 or 8 random heads did nothing. |
| **Mute one MLP** by replacing its output with its average | One of the two best, but not tied to one layer (below). |
| **Steer** layer 7 away from "correct grammar" | Works alone, and beats random directions. Adds nothing on top of the others. |
| **Combine and tune** | 17 rounds. Stronger versions correct less and garble more. |

A separate idea, re-checking the finished transcript with learner-mistake rules, is not surgery. It did best
on the project's own sentences and poorly on learners': silent fixes fell from 5.2% to 3.3%, but it changed 4.8% of
correct sentences.

### Best trade-offs

No design below is beaten on both silent fixes and word errors.

*One method at a time, own test sentences (960 clips)*

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| subtract prior, strength 0.6 | 7.1% | 66.7% | 3.1% | 14.2% |
| subtract prior, strength 0.5 | 7.9% | 68.8% | 2.3% | 9.1% |
| attention to audio × 2, layers 6–11 | 8.8% | 69.6% | 1.2% | 6.9% |
| layer 9 MLP muted | 9.0% | 74.4% | 1.5% | 5.8% |
| steer layer 7, strength 4 | 9.8% | 72.1% | 1.0% | 5.6% |

*Surgery only, learner practice sentences (600 clips)*

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| strong (MLP 9, audio × 1.75, steering 2) | 3.0% | 82.0% | 0.7% | 6.1% |
| **chosen** (MLP 9, audio × 1.5) | 3.3% | 82.0% | 0.3% | 5.5% |
| audio × 1.5, steering 4 | 4.7% | 81.7% | 0.3% | 5.0% |
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |

## Did the explanations hold up?

Each explanation was tested instead of assumed.

- **"There is a grammar-correction layer." Not supported.** Muting the layer 9 MLP helps, but muting layer
  6 or 7 instead helps about as much. The habit looks spread out.
- **"There is a grammar direction." Partly supported.** Steering along a direction measured from 36 sentence
  pairs cut silent fixes from 13.5% to 9.8%. Random directions gave 12.9 to 13.3%, and directions from shuffled
  labels 13.5 to 13.8%.
- **"Whisper hears the mistake, then overwrites it late." Not supported.** The pattern showed up in 81% of
  silently corrected clips, and in 77% of clips where the speaker was correct all along.
- **"The audio enters the decision late in the decoder." Supported.** Swapping in cross-attention outputs from
  the other recording moved the decision most in layers 9 and 10.
- **"The surgery does the work, not the extras." Supported.** Without surgery, the combined design's other
  parts only took silent fixes from 15.6% to 14.2%.

## Speed

Median time per clip on an Apple GPU, encoder and decoder together, same clips in random order.

| Design | Median | 90th percentile | Added |
|---|---|---|---|
| plain Whisper | 345 ms | 460 ms |  |
| chosen design | 340 ms | 447 ms | −4 ms |
| strong + habit removal + word rule | 737 ms | 985 ms | +393 ms |
| strong + habit removal | 563 ms | 778 ms | +218 ms |
| strong | 354 ms | 475 ms | +10 ms |

The version with habit removal and a word rule also breaks the speed limit of 300 ms, because it runs the
decoder three times.

## Limits

- **Computer voices only.** Every clip is macOS `say`. No real speaker or learner accent was tested.
- **Written mistakes.** The learner sentences come from essays, not speech.
- **Transcripts were not checked by ear.** The reference is the text given to the synthesiser. For
  very short sounds the voice itself may be unclear.
- **Rougher formatting.** Surgery sometimes drops capitals or the final full stop. The scores ignore both.
- **`small.en` only.** The settings will not carry over to a larger Whisper, though the search can be rerun.
- **Many designs saw the same practice sets,** so practice scores are optimistic.
- **The target changed once after a result was seen.** The first sealed test failed on the project's own
  sentences, and the project then decided to judge on learners' sentences only, using fresh ones.
- **Two of the four final voices** (Aman and Samantha) also read practice clips, with different sentences.
- **The sentences and the word rules share an author.** The learner sentences do not.

## Two bugs worth knowing

With PyTorch 2.11 on Apple GPUs, `scaled_dot_product_attention` silently returned wrong cross-attention for decoder
inputs of 2 to 8 tokens over Whisper's 1,500 audio frames. `operate` switches to Whisper's own attention on
that hardware. Check this first if results there look odd.

A smaller trap: `whisper.log_mel_spectrogram` scales a batch by its loudest sound, so clips converted together
affect each other. Doing that by mistake changed 17 of 960 transcripts, enough to move the chosen design's word errors
from just inside the limit to just over it. That margin is thin.

## Reproducing it

[`data/README.md`](../data/README.md) rebuilds the audio, and each experiment is one command (see the
[README](../README.md#reproduce-the-results)). The same sentences and splits come back every time. The audio is
close but not identical, because two of the macOS voices vary between runs, so expect small differences.

The numbers here were measured with the research scripts this package was cleaned up from. After the cleanup, the package was run again on all 960 fresh clips. It produced the same transcripts as the research scripts, word for word, both plain and operated.

## Data credit

The learner sentences are from the Write & Improve corpus, under a licence for non-commercial research and
education. None of them are in this repository.

Helen Yannakoudakis, Øistein E. Andersen, Ardeshir Geranpayeh, Ted Briscoe and Diane Nicholls. 2018.
Developing an automated writing placement system for ESL learners. *Applied Measurement in Education*,
31(3), 251–267.
