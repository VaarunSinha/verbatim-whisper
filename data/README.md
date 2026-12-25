# Test data

Every sentence comes as a pair, one with a grammar mistake and one without, read aloud by several
computer voices, once clean and once in noise. Only the sentences written for this project are in
this repository. The audio is rebuilt on your machine, and the learner corpus is a separate download.

| Set | Sentences | Clips | Used for |
|---|---|---|---|
| `practice` | 96 pairs written for this project, 12 kinds of mistake | 1,536 | choosing every design |
| `sealed` | 96 new pairs, same 12 kinds | 1,536 | one final test |
| `learner_practice` | 150 pairs from real learners' writing | 600 | choosing the learner design |
| `learner_sealed` | 240 more | 960 | one final test |
| `learner_fresh` | 240 more | 960 | one final test, after the pass rule changed |

## Rebuild it

You need a Mac, because the voices are macOS voices (Rishi, Tara, Aman, Samantha, Moira, Tessa,
Daniel and Karen), and `ffmpeg`.

```bash
python -m data.own_sentences
```

For the learner sets, download W&I+LOCNESS v2.1 from the
[BEA 2019 shared task](https://www.cl.cam.ac.uk/research/nl/bea2019st/), unpack it, and point the
script at its `m2` folder:

```bash
python -m data.learner_sentences path/to/wi+locness/m2
```

The scripts pick the same sentences, voices and noise every time. The macOS voices themselves vary
slightly between runs, so expect scores to move by a clip or two.

## About the learner corpus

Write & Improve is a site where people learning English submit their writing, and Cambridge
annotators mark the mistakes. Only sentences with exactly one grammatical mistake
are used. LOCNESS,
the other half of the download, is by native speakers and is not used.

The corpus is licensed for **non-commercial research and education only**. That is why no sentence
or transcript from it is in this repository, only scores. If you use it, cite
[Yannakoudakis et al. (2018)](../CITATION.cff).
