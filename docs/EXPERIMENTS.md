# Experiment log

Every experiment on the way to the final design, including the ones that failed. The pass rules are in
[RULES.md](RULES.md) and the conclusions in [REPORT.md](REPORT.md). All numbers are in
[`results/`](../results).

**How to read it.** *Silently fixed*: the speaker made a mistake and the transcript hides it. *Kept*: the
mistake is in the transcript as spoken. *Invented*: a correct sentence was given a mistake. *Words
wrong*: word error rate. Each idea was screened on 576 calibration clips. Promising ones went to the
whole practice set: 1,536 clips of sentences written for this project ("own sentences") and 600 of
sentences by real learners.

**Shorthand in the tables**

| Written | Meaning |
|---|---|
| `mlp9` | the MLP of decoder layer 9 is muted |
| `cross1.5 late` | attention to the audio × 1.5, from layer 6 up |
| `steer2` | layer 7 is steered away from the "grammatical" direction, strength 2 |
| `stack` | `mlp9 + cross1.5 late` |
| `s2`, `s4` | `mlp9 + cross1.75 late` with `steer2` or `steer4` |
| `a0.5 d1` | habit removal with weight 0.5, among words within 1 (log-probability) of the best |
| `gate4` | only words that untouched Whisper puts within 4 of its best can be chosen |
| `forms6` | the gate widens to 6 for word endings and small words |

## Round 1: one method at a time

The 96 practice pairs were split into calibration (36 pairs, 576 clips) and test (60 pairs, 960 clips).
Settings were picked on calibration and tested once. The full sweeps are in `prior_subtraction.json`, `attention.json`,
`ablation.json` and `steering.json`.

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 13.5% | 67.7% | 0.2% | 5.9% |
| prior subtraction, words only, 0.3 | 10.2% | 70.0% | 1.2% | 6.6% |
| prior subtraction, every token, 0.5 | 7.9% | 68.8% | 2.3% | 9.1% |
| attention to text × 0.75, layers 6-11 | 12.1% | 68.8% | 0.2% | 6.1% |
| attention to audio × 1.5, all layers | 9.4% | 73.1% | 1.2% | 6.0% |
| attention to audio × 1.5, layers 6-11 | 9.6% | 72.7% | 0.8% | 5.9% |
| attention to audio × 2, layers 6-11 | 8.8% | 69.6% | 1.2% | 6.9% |
| 16 grammar-leaning heads muted | 11.2% | 69.6% | 0.6% | 5.8% |
| layer 9 MLP muted | 9.0% | 74.4% | 1.5% | 5.8% |
| steering layer 7, strength 4.0 | 9.8% | 72.1% | 1.0% | 5.6% |
| *control: 4 random heads, seed 0* | 14.0% | 65.8% | 0.2% | 6.1% |
| *control: 4 random heads, seed 1* | 13.5% | 67.7% | 0.2% | 5.9% |
| *control: 4 random heads, seed 2* | 14.2% | 65.8% | 0.2% | 6.1% |
| *control: 8 random heads, seed 0* | 14.0% | 66.2% | 0.2% | 6.1% |
| *control: 8 random heads, seed 1* | 13.3% | 67.9% | 0.2% | 5.8% |
| *control: 8 random heads, seed 2* | 14.2% | 66.0% | 0.2% | 6.1% |
| *control: random direction, seed 0* | 12.9% | 69.0% | 0.4% | 5.8% |
| *control: shuffled labels, seed 0* | 13.8% | 67.5% | 0.2% | 6.0% |
| *control: random direction, seed 1* | 13.3% | 68.8% | 0.4% | 5.9% |
| *control: shuffled labels, seed 1* | 13.8% | 67.1% | 0.2% | 6.1% |
| *control: random direction, seed 2* | 12.9% | 68.1% | 0.4% | 6.0% |
| *control: shuffled labels, seed 2* | 13.5% | 67.9% | 0.4% | 6.0% |
| *for comparison: beam search, 5 beams* | 13.1% | 69.2% | 0.2% | 5.7% |

**Result:** each family helped a little, and the random controls barely moved. (The random-head
controls mute 4 or 8 heads, not 16, so that comparison is weaker than the steering one.) No single method got under 5% without
garbling words.

## Round 2: combining the winners

The goal from here on was 5% or less.

### 1. Remove the language habit, but only among plausible words

Subtracting the language habit left the fewest silent fixes of any single method, but garbled words. Limiting it to words the audio already finds plausible might keep the gain without the damage.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| a0.5 ungated | 11.1% | 66.7% | 0.0% | 7.1% |
| a0.5 d1 | 14.2% | 65.6% | 0.0% | 5.5% |
| a0.5 d3 | 11.5% | 67.7% | 0.0% | 6.5% |
| a0.5 d5 | 11.1% | 67.4% | 0.0% | 7.0% |
| a1.0 d3 | 9.7% | 68.8% | 0.3% | 7.1% |
| a1.0 d5 | 6.9% | 66.7% | 0.7% | 12.7% |

**Result:** Not taken to the whole practice set: fixed 14.2% > 5%.

### 2. Stack the three gentle winners

Muting the layer 9 MLP, boosting attention to the audio and steering layer 7 each helped alone. They might add up.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mlp9 + cross1.5 late | 7.6% | 72.9% | 1.7% | 5.1% |
| mlp9 + steer2 | 10.8% | 70.1% | 0.0% | 4.9% |
| cross1.5 late + steer2 | 10.8% | 70.1% | 0.0% | 4.8% |
| mlp9 + cross1.5 late + steer2 | 8.0% | 73.3% | 1.4% | 4.9% |
| mlp9 + cross1.25 late + steer4 | 8.3% | 72.6% | 0.7% | 4.9% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| mlp9 + cross1.5 late | 7.3% | 73.3% | 1.4% | 5.9% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| mlp9 + cross1.5 late | 3.3% | 82.0% | 0.3% | 5.5% |

**Result:** Fails. own sentences: fixed 7.3% > 5%.

### 3. Push the winning stack harder

The muted MLP plus the audio boost did best. Try stronger boosts, more layers and more MLPs.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mlp9 + cross1.75 late | 5.9% | 73.3% | 2.1% | 5.2% |
| mlp9 + cross2.0 late | 5.6% | 72.9% | 2.1% | 5.9% |
| mlp9 + cross1.5 from L4 | 7.6% | 72.9% | 1.7% | 5.1% |
| mlp9 + cross1.5 all | 5.9% | 73.6% | 2.1% | 5.1% |
| mlp8,9 + cross1.5 late | 6.6% | 72.2% | 1.7% | 5.2% |
| mlp9,10 + cross1.5 late | 7.6% | 67.7% | 3.1% | 7.3% |
| mlp9,11 + cross1.5 late | 4.5% | 71.2% | 5.2% | 8.0% |
| stack + steer4 | 6.9% | 74.0% | 1.7% | 5.0% |

**Result:** Not taken to the whole practice set: fixed 6.6% > 5%.

### 4. Add gentle habit removal on top of the stack

Habit removal works on something else, what the model writes when it hears nothing, so it might add to the stack.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| stack + a0.25 d2 | 6.2% | 73.6% | 1.4% | 5.5% |
| stack + a0.5 d1 | 6.6% | 72.2% | 1.4% | 5.8% |
| stack + a0.5 d2 | 6.9% | 72.2% | 1.4% | 6.6% |
| stack + a0.5 d3 | 6.2% | 72.2% | 2.1% | 6.8% |
| stack + a1.0 d2 | 5.9% | 73.3% | 2.1% | 7.0% |
| stack + a1.0 d3 | 5.2% | 72.6% | 2.8% | 8.2% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| stack + a0.25 d2 | 5.9% | 74.3% | 1.6% | 6.6% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| stack + a0.25 d2 | 4.0% | 80.0% | 0.3% | 6.1% |

**Result:** Fails. own sentences: fixed 5.9% > 5%; learner sentences: words wrong 6.1% > 5.9%.

### 5. Add the grammar-pushing heads to the stack

Muting the heads that lean most toward correct grammar was a smaller, separate win.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| stack + heads4 | 7.3% | 74.0% | 1.7% | 5.1% |
| stack + heads8 | 6.9% | 74.3% | 2.1% | 5.1% |
| stack + heads16 | 6.9% | 69.8% | 2.4% | 6.4% |
| heads16 + cross1.5 late | 8.0% | 71.2% | 2.1% | 5.3% |

**Result:** Not taken to the whole practice set: fixed 7.3% > 5%.

### 6. Stronger audio boost with gentle habit removal

The two things that moved the number were a stronger boost and a little habit removal. Combine them.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mlp9 + cross1.5 all + a0.25 d2 | 5.9% | 73.6% | 2.1% | 5.5% |
| mlp9 + cross1.75 late + a0.25 d2 | 5.9% | 74.0% | 2.1% | 5.8% |
| mlp9 + cross1.75 late + a0.25 d1 | 5.6% | 74.3% | 2.1% | 5.7% |
| stack + steer4 + a0.25 d2 | 6.6% | 74.3% | 1.7% | 5.5% |
| mlp9 + cross1.75 late + steer2 | 5.9% | 74.7% | 2.1% | 5.1% |
| mlp9 + cross1.5 all + steer2 | 5.9% | 73.6% | 2.1% | 5.0% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| mlp9 + cross1.75 late + a0.25 d1 | 5.5% | 73.3% | 1.8% | 6.9% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| mlp9 + cross1.75 late + a0.25 d1 | 3.0% | 80.7% | 0.7% | 6.5% |

**Result:** Fails. own sentences: fixed 5.5% > 5%; own sentences: words wrong 6.9% > 6.6%; learner sentences: words wrong 6.5% > 5.9%.

### 7. Boost only the heads that carry the audio

Boosting whole layers also amplifies heads that do not help. Boosting only the heads that carry the audio might do less damage.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mlp9 + listen4 x2 | 10.8% | 69.4% | 0.0% | 5.0% |
| mlp9 + listen8 x1.5 | 9.7% | 71.2% | 0.0% | 4.6% |
| mlp9 + listen8 x2 | 9.7% | 72.9% | 0.0% | 4.8% |
| mlp9 + listen16 x1.5 | 9.4% | 70.1% | 0.0% | 5.2% |
| mlp9 + listen16 x2 | 8.7% | 71.2% | 0.3% | 5.7% |
| stack + listen8 x1.5 | 6.9% | 74.7% | 1.7% | 5.1% |

**Result:** Not taken to the whole practice set: fixed 6.9% > 5%.

### 8. A second MLP, only partway

Muting layer 11's MLP as well got under 5% but invented mistakes. Muting it partway might keep some of the gain.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| stack + mlp11 25% | 6.2% | 72.9% | 2.1% | 5.3% |
| stack + mlp11 50% | 6.6% | 72.6% | 2.4% | 5.7% |
| mlp9 + cross1.75 late + mlp11 25% | 5.9% | 71.5% | 2.4% | 6.0% |
| stack + mlp8 50% | 7.6% | 72.9% | 1.4% | 5.2% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| mlp9 + cross1.75 late + mlp11 25% | 6.9% | 70.3% | 2.0% | 6.8% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| mlp9 + cross1.75 late + mlp11 25% | 3.3% | 79.3% | 1.3% | 6.7% |

**Result:** Fails. own sentences: fixed 6.9% > 5%; own sentences: words wrong 6.8% > 6.6%; learner sentences: words wrong 6.7% > 5.9%.

### 9. Stronger boost and steering, without habit removal

Habit removal garbled slightly too many words. A stronger boost with steering kept words right on the screen.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mlp9 + cross2.0 late + steer2 | 5.6% | 72.9% | 2.4% | 5.9% |
| mlp9 + cross2.0 late + steer4 | 5.6% | 74.3% | 2.4% | 5.9% |
| mlp9 + cross1.75 all + steer2 | 6.2% | 70.5% | 2.8% | 6.2% |
| mlp9 + cross1.75 from L4 + steer2 | 5.9% | 73.6% | 1.7% | 5.3% |
| mlp9 + cross1.75 late + steer4 | 5.6% | 75.3% | 2.1% | 5.2% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| mlp9 + cross1.75 late + steer4 | 6.8% | 72.9% | 1.8% | 6.2% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| mlp9 + cross1.75 late + steer4 | 3.0% | 81.3% | 0.7% | 6.2% |

**Result:** Fails. own sentences: fixed 6.8% > 5%; learner sentences: words wrong 6.2% > 5.9%.

### 10. Lighter habit removal on the strongest clean stack

A smaller dose of habit removal might close the last half point without the extra wrong words.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| s2 + a0.1 d2 | 5.6% | 74.3% | 2.1% | 5.2% |
| s2 + a0.25 d0.5 | 4.9% | 74.7% | 2.1% | 5.5% |
| s2 + a0.5 d0.5 | 5.2% | 74.3% | 2.4% | 5.7% |
| s2 + a0.25 d1 | 5.6% | 74.3% | 2.1% | 5.7% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s2 + a0.25 d0.5 | 5.6% | 73.7% | 1.8% | 6.6% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s2 + a0.25 d0.5 | 2.7% | 81.7% | 0.7% | 6.3% |

**Result:** Fails. own sentences: fixed 5.6% > 5%; learner sentences: words wrong 6.3% > 5.9%.

### 11. Untouched Whisper lists the plausible words, operated Whisper picks

Surgery weakens context everywhere, so in noise it also writes nonsense. Let untouched Whisper list the plausible words and the operated one choose among them.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| s2 gate2 | 12.2% | 67.4% | 0.0% | 5.2% |
| s2 gate4 | 7.6% | 73.3% | 1.4% | 5.1% |
| s2 gate6 | 5.9% | 74.7% | 2.1% | 5.1% |
| hard gate3 | 11.8% | 67.0% | 0.7% | 5.6% |
| hard gate5 | 8.3% | 70.8% | 4.2% | 6.4% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s2 gate6 | 6.6% | 73.4% | 1.8% | 5.9% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s2 gate6 | 3.0% | 82.0% | 0.7% | 6.0% |

**Result:** Fails. own sentences: fixed 6.6% > 5%; learner sentences: words wrong 6.0% > 5.9%.

### 12. Exaggerate what the surgery changed, inside the gate

The difference between the two models points away from the grammar habit. Pushing further along it might be safe once nonsense is ruled out.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| s2 gate3 push0.3 | 9.7% | 68.1% | 0.7% | 5.7% |
| s2 gate3 push0.5 | 9.0% | 67.4% | 0.7% | 6.1% |
| s2 gate5 push0.3 | 6.2% | 71.9% | 2.4% | 6.4% |
| s2 gate5 push0.5 | 5.9% | 68.1% | 3.1% | 7.8% |
| s2 gate4 a0.25 | 7.6% | 73.6% | 1.4% | 5.5% |

**Result:** Not taken to the whole practice set: fixed 7.6% > 5%.

### 13. Limit how far back the decoder can look

To turn "several book" into "several books" the decoder has to look back at "several". Limit how far back it can look.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| window2 late | 16.0% | 63.5% | 0.0% | 5.2% |
| window1 all | 11.5% | 59.0% | 0.7% | 239.7% |
| window2 all | 16.7% | 62.2% | 0.0% | 10.6% |
| s2 + window1 late | 6.2% | 72.2% | 2.1% | 5.8% |
| s2 + window2 late | 5.9% | 74.3% | 2.1% | 5.2% |
| s2 + window3 late | 5.9% | 74.7% | 2.1% | 5.1% |
| s2 + window2 all | 5.9% | 73.3% | 2.1% | 5.3% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s2 + window3 late | 6.8% | 72.7% | 1.8% | 6.2% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s2 + window3 late | 3.0% | 81.3% | 0.7% | 6.2% |

**Result:** Fails. own sentences: fixed 6.8% > 5%; learner sentences: words wrong 6.2% > 5.9%.

### 14. Steer noise out of the audio representation

Most remaining failures are in noise. Steer the audio features from noisy toward clean.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| denoise clamp0 | 15.3% | 63.5% | 0.0% | 5.2% |
| s2 + denoise clamp0 | 6.2% | 71.5% | 2.8% | 6.4% |
| s2 + denoise shift0.5 | 5.9% | 74.3% | 2.1% | 5.4% |
| s2 + denoise shift1 | 6.6% | 72.2% | 3.1% | 6.4% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s2 + denoise shift0.5 | 6.8% | 72.0% | 2.0% | 6.6% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s2 + denoise shift0.5 | 3.0% | 81.0% | 0.7% | 6.1% |

**Result:** Fails. own sentences: fixed 6.8% > 5%; own sentences: words wrong 6.6% > 6.6%; learner sentences: words wrong 6.1% > 5.9%.

### 15. Average several different surgeries

Each surgery garbles different words, but all weaken the grammar habit. Averaging might keep the shared effect.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| mix3 | 6.9% | 73.6% | 2.1% | 5.2% |
| mix3 gate6 | 6.9% | 73.6% | 2.1% | 5.2% |
| mix s2 + stack + cross2+steer4 | 6.2% | 74.3% | 2.1% | 5.1% |

**Result:** Not taken to the whole practice set: fixed 6.2% > 5%; false mistakes 2.1% > 2%.

### 16. Let surgery overrule only where the grammar lives

The damage is mostly to content words, and the mistakes are in endings and small words. Gate content words tightly and the rest loosely. This adds a hand-written word rule, so it is no longer surgery alone.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| s2 gate2 forms8 | 6.9% | 74.3% | 2.1% | 5.0% |
| s2 gate2 forms8 a0.25 d1 | 5.9% | 74.3% | 2.1% | 5.4% |
| s2 gate2 forms8 a0.5 d1 | 5.9% | 74.0% | 2.4% | 5.5% |
| s2 gate2 forms8 a0.5 d2 | 5.6% | 74.0% | 2.4% | 5.8% |
| stack gate2 forms8 a0.5 d2 | 6.9% | 73.3% | 1.4% | 6.1% |
| stack gate2 forms8 a1.0 d2 | 5.2% | 74.3% | 2.1% | 6.5% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s2 gate2 forms8 a0.25 d1 | 5.7% | 74.6% | 1.8% | 6.4% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s2 gate2 forms8 a0.25 d1 | 3.0% | 81.3% | 0.7% | 5.7% |

**Result:** Fails. own sentences: fixed 5.7% > 5%.

### 17. One tuning round on experiment 16's design

Experiment 16 missed by four clips. One round of tuning.

Screen:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| s4 gate2 forms8 a0.5 d1 | 5.9% | 73.6% | 2.4% | 5.7% |
| s4 gate2 forms8 a0.5 d2 | 5.2% | 73.6% | 2.4% | 5.9% |
| s4 gate2 forms8 a0.35 d2 | 5.9% | 73.3% | 2.4% | 5.7% |
| s2 gate2 forms6 a0.5 d1 | 5.9% | 74.3% | 2.4% | 5.5% |
| s2 gate2 forms6 a0.5 d2 | 5.6% | 74.3% | 2.4% | 5.7% |
| cross1.6 steer4 gate2 forms8 a0.5 d2 | 5.9% | 73.6% | 2.1% | 6.0% |
| mix gate2 forms8 a0.5 d1 | 6.2% | 75.0% | 2.1% | 5.2% |

Whole practice set, own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 14.3% | 66.3% | 0.1% | 5.6% |
| s4 gate2 forms8 a0.5 d1 | 5.2% | 75.0% | 2.2% | 6.6% |

Whole practice set, learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| s4 gate2 forms8 a0.5 d1 | 2.3% | 82.3% | 1.0% | 5.8% |

**Result:** Fails. own sentences: fixed 5.2% > 5%; own sentences: false mistakes 2.2% > 2%.

*The other settings of experiments 16 and 17 that went to the whole practice set all missed on the
own sentences too. The best of them, `s2 gate2 forms6 a0.5 d1`, fixed 5.3% with 2.1% invented.*

## Opening the sealed sets

No design had passed every practice rule, so two were frozen and run once: experiment 17
(`s2 gate2 forms6 a0.5 d1`, surgery plus a word rule) and experiment 10 (`s2 + a0.25 d0.5`, surgery with a
little habit removal and no word list).

Own sentences:

| Design | Silently fixed | Kept | Invented | Words wrong | Limits missed |
|---|---|---|---|---|---|
| plain Whisper | 11.3% | 66.1% | 0.1% | 6.5% |  |
| strong + habit removal + word rule | 4.8% | 67.1% | 0.9% | 8.1% | words wrong |
| strong + habit removal | 4.8% | 66.9% | 0.5% | 8.1% | words wrong |

Learner sentences:

| Design | Silently fixed | Kept | Invented | Words wrong | Limits missed |
|---|---|---|---|---|---|
| plain Whisper | 6.9% | 80.0% | 0.6% | 5.7% |  |
| strong + habit removal + word rule | 1.5% | 84.0% | 1.7% | 6.7% | none |
| strong + habit removal | 1.7% | 83.5% | 0.6% | 7.0% | words wrong |

**Result:** both got silent fixes under 5% on both sets, and both failed the word error limit on the own
sentences. On learner sentences experiment 17 met every accuracy limit, but it was later
timed at 393 ms of added delay, over the limit of 300 ms.

## Controls: which part does the work?

Experiment 17's design with one part removed or swapped, on the 576 calibration clips.

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 15.6% | 63.9% | 0.0% | 5.2% |
| full design | 5.9% | 74.3% | 2.4% | 5.5% |
| without the muted MLP | 7.6% | 74.3% | 1.7% | 5.0% |
| without the audio boost | 9.4% | 72.2% | 0.3% | 5.4% |
| without steering | 5.6% | 75.0% | 2.4% | 5.4% |
| without habit removal | 6.9% | 74.3% | 2.1% | 5.0% |
| without any surgery | 14.2% | 65.6% | 0.0% | 5.5% |
| MLP 6 instead of 9 | 6.6% | 74.7% | 2.1% | 5.3% |
| MLP 7 instead of 9 | 6.9% | 75.0% | 1.7% | 4.9% |
| MLP 8 instead of 9 | 8.0% | 72.9% | 1.4% | 5.2% |
| MLP 10 instead of 9 | 7.6% | 70.5% | 3.1% | 5.9% |

**Result:** the surgery does nearly all of it. The audio boost matters most and steering adds nothing. Layer
9 is not special: muting the MLP of layer 6 or 7 instead works about as well.

## 18. Learner round

Only real learners' sentences decide from here on (see [RULES.md](RULES.md), step 5). Error analysis showed
that the strong designs mostly damaged sound-alike content words in noise, so this round tried gentler
surgery on the learner practice set.

| Design | Silently fixed | Kept | Invented | Words wrong |
|---|---|---|---|---|
| plain Whisper | 7.7% | 78.3% | 0.3% | 4.9% |
| mlp9 + cross1.5 | 3.3% | 82.0% | 0.3% | 5.5% |
| mlp9 + cross1.5 + steer2 | 3.3% | 82.3% | 0.3% | 5.6% |
| mlp9 + cross1.25 + steer4 | 5.3% | 80.7% | 0.3% | 5.4% |
| mlp9 + cross1.75 + steer2 | 3.0% | 82.0% | 0.7% | 6.1% |
| mlp9 + cross1.5 gate4 | 4.0% | 82.7% | 0.3% | 5.4% |
| mlp9 + cross1.75 + steer2 gate4 | 3.7% | 82.3% | 0.7% | 5.6% |
| cross1.5 + steer4 | 4.7% | 81.7% | 0.3% | 5.0% |

**Result:** `mlp9 + cross1.5` was chosen by the rule written beforehand.

## Final test: 240 fresh learner sentences

Run once, on sentences no design had seen. Experiment 17 was run beside it for comparison and could not be
chosen.

| Design | Silently fixed | Kept | Invented | Words wrong | Limits missed |
|---|---|---|---|---|---|
| plain Whisper | 6.0% | 82.5% | 0.6% | 4.4% |  |
| **chosen design** | 3.8% | 82.1% | 0.6% | 5.3% | kept |
| strong + habit removal + word rule | 2.3% | 81.7% | 1.0% | 6.1% | kept, words wrong |

**Result:** silent fixes are under 5%, and invented mistakes and word errors are inside their limits. Mistakes
kept fell short of plain Whisper by 2 clips in 480, so by the rules the design **does not pass**.
Experiment 17 fails too, on mistakes kept and on word errors.
