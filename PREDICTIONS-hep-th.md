# Predictions for hep-th

Drafted on 30 December 2026, 10:30 UTC, before the data of hep-th were downloaded. They bind from
the moment this file is committed to the repository, which has to come before the download.

## The question

In quant-ph, growth changed around the beginning of 2025. More than half of last year's growth came
from more papers per person and smaller teams, and the same people wrote more than before. Is this
a matter of quantum physics, with its anniversary year, its money and its newcomers? Or does it
happen wherever a paper can be written without a laboratory?

High-energy theory (hep-th) is a good place to ask. The Year of Quantum hardly concerns it, and its
experimental twin, hep-ex, shares its conferences but not its way of working.

## What is known already

These facts cannot confirm anything.

* Contaldi (arXiv:2610.34449) counts all papers listed in hep-th. They grew by 4.3% in January to
  September 2025 and by 21.6% in the same months of 2026, with a break in December 2025. For
  quant-ph he gives 33.6% and September 2025. For hep-ex he finds no break in 2025 or 2026. As far
  as we could see, he says nothing about teams or single authors in hep-th.
* Papers from hep-th that are cross-listed to quant-ph are in our data: 336 in 2025 and 474 in 2026,
  up by 41%. Papers by one author went from 19.5% of them in 2024 to 28.3% in 2026, and the mean
  team from 2.9 to 2.5. They are some of the papers tested below, so predictions B and C start with
  a hint.
* A study of single authors across physics (arXiv:2612.20869) exists. We have seen only its title
  and a few lines of its introduction.

## Sample

Papers with hep-th as primary category, twelve-month windows ending on 27 December 2026, the
settings of version 1.0.0 unchanged:

```bash
arxiv-trends --category hep-th --control hep-ex --end 2026-12-27 --paper
```

The growth model carries terms for the deadlines of a quantum conference (QIP). They have no business
in hep-th, but stay, so that the settings are the same; the table `onset_robustness.csv` shows the date without them.

## Main predictions

| | Quantity | Prediction | Where | Rule |
| --- | --- | --- | --- | --- |
| **A** | Papers per submitter | above its usual change | `tests.csv`, `per_submitter` | above, and p < 0.05 |
| **B** | Papers signed by the same people in their third year, against their own past | above earlier generations | `tests.csv`, `signed` | above, and p < 0.05 |
| **C** | Mean number of authors | falls | `data/papers.parquet` | a larger fall, in per cent, than in any year from 2001 to 2025 |

The p-values are those before correction, as the verdict on the whole needs two predictions at once.

**The story holds in hep-th** if A is confirmed, and B or C as well.

**It fails** if hep-th did grow faster but A is not confirmed, although the test was sharp enough.
Then the growth is a matter of more people, and what we saw belongs to quant-ph.

**Anything else is undecided**, and will be called that.

A test is *sharp enough* if it could have seen what happened in quant-ph: papers per submitter 14
points above the usual change, and papers signed 34% above earlier generations. If such an effect
would lie inside the 95% range of the usual values, the test says nothing in either direction.

This matters, because hep-th is smaller. We thinned quant-ph at random by submitter, twelve times
each, and counted how often p < 0.05 was reached:

| Primary papers in the last year | A | B |
| --- | --- | --- |
| 17 248 (all of quant-ph) | yes | yes |
| about 5 900 | 12 of 12 | 12 of 12 |
| about 3 600 | 12 of 12 | 2 of 12 |

Thinning also removes papers signed with others, so for B the true chances are better than this.

## The date

* **D.** The program finds a change in the growth of hep-th, and its median date is later than in
  quant-ph (March 2025). Best guess: June 2025. It counts as confirmed between April and December
  2025.

The guess is Contaldi's break in hep-th, moved back by the six months that lie between his date
and ours in quant-ph. The program marks where a curve leaves its old path, he marks a corner, so ours comes earlier.

If hep-th turned first, the order in our story is wrong: a tool that reaches both fields at once
should not leave quant-ph behind.

## Is it only the quantum part of hep-th?

* **E.** A and C keep their direction, and at least half of their size, when all papers
  cross-listed to quant-ph are left out.

If they do not, interest in quantum physics explains them better than tools do.

## Guesses, to be scored but not to decide anything

| Quantity | Guess | Range that counts as a hit |
| --- | --- | --- |
| Growth over the last twelve months | 30% | 22% to 40% |
| Change in papers per submitter | +7% | +3% to +12% |
| Change in the mean team size | -7% | -12% to -3% |
| Change in the share of papers by one author | +4 points | +2 to +8 points |
| People with three or more submissions in a month, since the cap | -90% | below -75% |
| Growth of hep-ex | no change of pace | as reported by the program |

The effects are guessed to be about half to two thirds of those in quant-ph, because the growth is.

Page lengths, the spread of abstract lengths and revisions will be reported, but nothing is predicted for
them. In a field of this size the tests are too blunt: even at a third of quant-ph they found the
change in pages once in twelve times.

## Rules

* One look, with the settings above. If the program fails on this category and has to be mended,
  the mending is described here.
* Every result is added below, whatever it is, and nothing above this line is changed afterwards.
* Confirmed predictions would show that the pattern is not special to quant-ph. They would not show
  that tools caused it.

---

## Outcome

Looked at once, on 30 December 2026, about 11:20 UTC. 117 089 papers, of which 5 825 in the last
twelve months.

### What went otherwise than written above

* **The order.** The data were downloaded between 07:46 and 10:13 UTC on 30 December, before this
  file was drafted at 10:30, not after it as its first line says. The predictions were written without
  any sight of the data, but the file cannot prove it.
* **The mending.** Version 1.0.0 ran to the end, with more than a thousand numerical warnings. They came
  from an exploratory part that is not used here: it fitted the share of papers cross-listed to
  computer science around each event, and in hep-th these are a handful a year. Such shares are now left
  out (version 1.0.1). A redundant column in the search for breaks was removed as well. The tables of the
  tests and of the growth model are identical before and after.
* **A glimpse.** While the warnings were traced, some rows of that exploratory part were seen, among them
  the share of single authors around one past event. No predicted quantity was seen.
* **hep-ex** comes from an older download that ends on 23 December.

### Main predictions

| | Result | Usual | 95% of usual values | p | Reading |
| --- | --- | --- | --- | --- | --- |
| **A** Papers per submitter | +11.3% | -0.5% | -4.5% to +3.7% | < 0.0001 | confirmed |
| **B** Papers signed by the same people | +0.4% | -22.3% | -28.6% to -15.4% | 0.003 | confirmed, 29% above earlier generations |
| **C** Mean number of authors | -3.8% (2.57 to 2.48) | | largest earlier fall -2.3%, in 2023 | | confirmed |
| **D** Date of the change | July 2025 | | 95% interval August 2024 to December 2025 | | confirmed |
| **E** Without papers cross-listed to quant-ph | A +11.1% (all: +11.4%), C -3.3% | | largest earlier fall -2.4% | | confirmed |

**By the rule above, the story holds in hep-th.** For E both numbers are plain changes between
twelve-month windows, which is why the first differs slightly from that in A.

### Guesses

| Quantity | Guess | Result | |
| --- | --- | --- | --- |
| Growth over the last twelve months | 30% (22% to 40%) | 44% | miss, too low |
| Change in papers per submitter | +7% (+3% to +12%) | +11% | hit |
| Change in the mean team size | -7% (-12% to -3%) | -3.8% | hit, near the edge |
| Change in the share of papers by one author | +4 points (+2 to +8) | +6.0 points (21.7% to 27.7%) | hit |
| Three or more submissions in a month, since the cap | -90% (below -75%) | -98% | hit |
| Growth of hep-ex | no change of pace | none found | hit |

### What tempers this

* More people are the larger part of the growth. The number of submitters rose by 29%, as in quant-ph,
  and makes 70% of it (68% there); papers per submitter make the rest. Counted by the people who sign,
  smaller teams give only 11% of the growth, against 35% in quant-ph.
* The date does not show that hep-th came after quant-ph: the two intervals overlap widely.
* hep-ex grew by 14%, and the ratio of hep-th to hep-ex shows no change beyond ordinary variation
  (false-alarm probability 0.105). The same holds for quant-ph (0.055). The change is clear in each
  field alone, not against hep-ex.
* Teams shrank by less than guessed, and C was one of the predictions that started with a hint.

### Without predictions

Pages +2.6% (p = 0.70) and papers revised within 30 days (p = 0.96) show no clear change. Abstracts
became more alike in length: the spread fell by 7.9% (p = 0.006, corrected 0.013).
