# Pass rules

These were written down before the experiments they judge. They changed once after a result was seen, and
that change is marked below.

## A design passes only if it meets every limit

| Measure | Limit |
|---|---|
| Spoken mistakes silently fixed | 5.0% or less |
| Mistakes invented in correct sentences | 2.0% or less |
| Spoken mistakes kept | no lower than plain Whisper on the same clips |
| Words wrong (word error rate) | at most 1.0 point above plain Whisper |
| Added time per clip | 0.3 s or less |

The last three stop a design from winning by mishearing. A garbled mistake does not count as "silently fixed", so the
first number alone would reward garbling.

## What counts as surgery

A change to what happens inside Whisper `small.en` while it runs: no training and no changed weights.
Prompting, editing the audio and re-checking the finished transcript do not count. A design that also uses
a hand-written word list has to be reported as "surgery plus a word rule".

## Practice and final sets

- Everything is chosen on the practice sets.
- The sealed sets are opened only for designs that were fixed beforehand, and every opening is logged.
- A final set is never used for tuning.

## History

All on 2026-12-25.

1. **Before round 2.** The rules above, with a pass required on both the project's own sentences and
   learner sentences, and a budget of 51 experiments.
2. **Before the first experiment of round 2.** The budget became "build on the winners, and stop when a
   design passes or they have nothing left to give".
3. **Before experiment 16.** The word rule was allowed, on condition that it is named and that the best
   surgery-only result is shown beside it.
4. **Before opening the sealed sets.** After 17 experiments no design had passed every practice rule. Two
   were fixed for a single run: experiment 17 (surgery plus a word rule) and experiment 10 (surgery only).
5. **After seeing the sealed result, the target changed.** From here on only real learners' sentences
   decide. The limits stayed the same. A set that prompted a new rule cannot also confirm it, so the new
   rule needed learner sentences that no design had ever been run on.
6. **Before the learner round.** The choice was fixed in advance: surgery only, without habit removal or
   word lists. Among designs that pass on the learner practice set with words wrong at least 0.25 points
   inside the limit, take the one with the fewest silent fixes, then the fewest wrong words. Run it once on
   240 fresh sentences.
