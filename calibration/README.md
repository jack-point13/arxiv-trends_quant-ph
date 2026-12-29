# Calibration

Written by arxiv-trends 0.13.0. All data here are invented; no real paper is used.

## The tests of the submitter and the record

One invented archive, in the form the tests expect. In this order:
days of submission; people and their careers; who leads each paper; its
other authors; who submits it; the cap; length, abstract and revisions.

Kinds of world:

- **calm**: nothing changes: growth goes on at the old pace, and there is no cap. Every quantity should be silent.
- **tools**: from 2025 people and papers change as in Planted, but there is no cap. The quantities about people and papers should speak; the three about the cap should be silent.
- **cap**: the same, and from 1 October 2026 the cap is in force. Everything should speak. How often it does is the power of the test for effects of this size.

### Assumptions common to all worlds

| parameter | value | meaning |
| --- | --- | --- |
| `per_day` | (7.8, 8.1, 8.3, 8.4, 9.1, 9.2, 9.8, 10.3, 11.1, 11.9, 12.5, 13.0, 13.7, 14.2, 15.2, 17.2, 20.0, 21.4, 23.6, 27.3, 32.6, 47.5) | papers per day in each year from 2005 to 2026 (rounded from the archive; the calm world leaves this path after 2024) |
| `calm_growth` | 0.1 | growth per year after 2024 in the calm world |
| `weekday` | (1.31, 1.25, 1.27, 1.27, 1.04, 0.38, 0.49) | weight of each day of the week, Monday to Sunday (average of 2015 to 2024 in the archive) |
| `day_noise` | 0.05 | spread of the daily rate, on a logarithmic scale, on top of Poisson noise |
| `people` | 90000 | people who may ever write, most of whom never do |
| `entry_growth` | 0.085 | growth per year of the number of people who start |
| `stayers` | 0.28 | share of people with a long career (Gamma distributed, mean 18 years); the others stay 2.4 years on average |
| `inequality` | 1.15 | spread of how much people write, on a logarithmic scale |
| `busy` | (0.004, 17.0) | share of exceptionally busy people, and how many times more they write; set so that about 0.9% of the papers of the year before the cap would be above it if first authors submitted, as in the archive |
| `group_size` | 12 | people in a group, from which co-authors are drawn first |
| `solo` | 0.1 | share of papers with one author at the end of 2024, after a steady fall from 0.29 in 2005 that goes on in the calm world |
| `team` | (3.3, 4.9) | mean size of a team with two or more authors in 2005 and in 2025 |
| `lead_last` | 0.5 | chance that the person who leads a paper stands last and not first |
| `habit` | (2.2, 1.2) | Beta distribution of how readily a person submits; among the authors one submits with probability proportional to its square |
| `pages` | (8.0, 0.22, 0.25, 0.55) | pages of a paper: level in 2005, added per year, added per author, and spread on a logarithmic scale |
| `words` | (120.0, 1.6, 0.38) | words of an abstract: level in 2005, added per year, and spread on a logarithmic scale |
| `pages_stated` | 0.62 | share of papers whose authors state the number of pages |
| `revised` | (0.17, 0.002) | share of papers revised within thirty days: level in 2005 and added per year |

### Planted effects (`tools` and `cap`)

The effects put into the worlds ``tools`` and ``cap``. All begin on 1 January 2025 and reach their full size at the end of 2026.

| parameter | value | meaning |
| --- | --- | --- |
| `output` | 0.35 | people who started before mid-2023 write this much more per year of the effect, up to one and a half years, relative to newer people |
| `solo` | 0.17 | share of papers with one author at the end |
| `team` | 0.45 | authors per team lost per year, over 1.3 years |
| `pages` | 0.18 | rise of the number of pages, on a logarithmic scale |
| `words` | 0.09 | rise of the length of abstracts, on a logarithmic scale |
| `words_spread` | 0.22 | fall of the spread of abstract lengths, as a share |
| `revised` | 0.05 | added share of papers revised within thirty days |
| `obey` | 0.93 | chance that a submission above the cap is passed on to a co-author with a place left |

### Results

Shares of worlds, in per cent, by the reading after the correction for the number of tests. `p_below_5pct` is before that correction. Values are in the units of the test (per cent or points).

| quantity | world | worlds | as_expected_pct | opposite_pct | changed_pct | not_enough_data_pct | p_below_5pct | median_value | median_usual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| three_plus | calm | 20 | 0.0 | 0.0 | 0.0 | 45.0 | 5.0 | -11.5 | -4.5 |
| exactly_two | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 | -6.0 | 0.5 |
| own_share | calm | 20 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |  |  |
| signed | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -32.4 | -40.8 |
| submitted | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -35.7 | -45.0 |
| alone | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -49.1 | -51.5 |
| per_submitter | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | -0.5 |
| pages | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.5 | -0.4 |
| spread | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.7 | -0.1 |
| revised | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.0 | 0.0 |
| pages (other categories) | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.5 | -0.3 |
| words (other categories) | calm | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | -0.1 | -0.2 |
| three_plus | tools | 20 | 0.0 | 15.0 | 0.0 | 0.0 | 20.0 | -0.6 | -1.1 |
| exactly_two | tools | 20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 0.3 |
| own_share | tools | 20 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |  |  |
| signed | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | -1.7 | -40.6 |
| submitted | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 7.0 | -44.8 |
| alone | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 39.4 | -51.3 |
| per_submitter | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 7.7 | -0.5 |
| pages | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 13.7 | -0.5 |
| spread | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | -16.1 | -0.1 |
| revised | tools | 20 | 0.0 | 0.0 | 80.0 | 0.0 | 90.0 | 3.3 | -0.0 |
| pages (other categories) | tools | 20 | 95.0 | 0.0 | 0.0 | 0.0 | 95.0 | 13.0 | -0.3 |
| words (other categories) | tools | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 6.8 | -0.2 |
| three_plus | cap | 20 | 85.0 | 0.0 | 0.0 | 0.0 | 85.0 | -66.5 | -2.0 |
| exactly_two | cap | 20 | 10.0 | 0.0 | 0.0 | 0.0 | 10.0 | 3.8 | 0.4 |
| own_share | cap | 20 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 |  |  |
| signed | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | -2.5 | -40.8 |
| submitted | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 6.3 | -44.9 |
| alone | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 38.7 | -51.7 |
| per_submitter | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 7.8 | -0.5 |
| pages | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 13.3 | -0.4 |
| spread | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | -16.5 | 0.3 |
| revised | cap | 20 | 0.0 | 0.0 | 85.0 | 0.0 | 85.0 | 3.5 | 0.0 |
| pages (other categories) | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 12.6 | -0.5 |
| words (other categories) | cap | 20 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 6.9 | -0.2 |

Calm worlds with at least one false finding: 0 of 20.

What was expected of each quantity: `three_plus` (people with three or more submissions) down; `exactly_two` (people with exactly two submissions) up; `own_share` (own submissions of people above the cap) down; `signed` (papers signed per person) up; `submitted` (papers submitted per person) up; `alone` (papers written alone per person) up; `per_submitter` (papers per submitter) up; `pages` (pages) up; `spread` (spread of abstract lengths) down; `revised` (papers revised within 30 days) in either direction.

`worlds.csv` holds every test of every world. To look at one: `from arxiv_trends.calibration import world; papers = world("cap", 3)`.

## The date of the change of growth

A series of daily counts is drawn from a known smooth curve with weekly noise, and goes through the same analysis as the real one. The true date is where the known curve stands five percentage points a year above its old rate, the same definition as in the analysis. An error below zero means that the date came out too early.

| parameter | value | meaning |
| --- | --- | --- |
| `level` | 12.6 | papers per day at the start of 2018 |
| `growth` | 0.11 | growth per year of the logarithm before the change |
| `week_noise` | 0.1 | spread of the weekly rate, on a logarithmic scale |
| `week_memory` | 0.18 | correlation of neighbouring weeks |
| `weekday` | (1.31, 1.25, 1.27, 1.27, 1.04, 0.38, 0.49) | weight of each day of the week, Monday to Sunday |
| `cases` | (('sigmoid', '2024-06-01', 6, 0.3), ('sigmoid', '2024-06-01', 24, 0.35), ('sigmoid', '2025-06-01', 18, 0.35), ('sigmoid', '2025-12-01', 24, 0.45), ('bend', '2024-01-01', 12, 0.15), ('bend', '2024-10-01', 24, 0.25), ('bend', '2025-06-01', 12, 0.4), ('bend', '2025-06-01', 36, 0.4)) | the changes: curve, centre, width in months, and strength (added growth per year; for a bend, added per year and year) |

### Results

| curve | centre | width_months | strength | true_date | series | found_pct | in_95_range_pct | in_50_range_pct | median_error_months | error_q25 | error_q75 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sigmoid | 2024-06-01 | 6 | 0.3 | 2024-03-26 | 400 | 100.0 | 99.8 | 33.8 | -4.3 | -6.3 | -3.4 |
| sigmoid | 2024-06-01 | 24 | 0.3 | 2023-08-08 | 400 | 100.0 | 100.0 | 71.0 | -2.8 | -4.8 | -0.8 |
| sigmoid | 2025-06-01 | 18 | 0.3 | 2024-10-20 | 400 | 100.0 | 99.2 | 68.5 | -1.1 | -3.2 | 0.9 |
| sigmoid | 2025-12-01 | 24 | 0.5 | 2024-12-20 | 400 | 100.0 | 99.2 | 71.0 | -0.2 | -2.2 | 1.9 |
| bend | 2024-01-01 | 12 | 0.1 | 2024-04-09 | 400 | 100.0 | 99.8 | 75.8 | -0.8 | -2.8 | 1.2 |
| bend | 2024-10-01 | 24 | 0.2 | 2024-06-24 | 400 | 100.0 | 100.0 | 77.0 | -0.3 | -2.3 | 1.7 |
| bend | 2025-06-01 | 12 | 0.4 | 2025-05-06 | 400 | 100.0 | 98.5 | 62.5 | -0.7 | -2.6 | 1.3 |
| bend | 2025-06-01 | 36 | 0.4 | 2024-04-26 | 400 | 100.0 | 99.8 | 70.5 | 0.6 | -1.4 | 2.6 |

## What this does not show

- The worlds contain only what was put into them. Habits that real people have and the invented ones lack can still fool a test.
- Planted effects were chosen to be sensible, not measured. The power for a weaker effect is lower.
- Names are unique here more often than in reality, where different people share one.
- The assumptions were adjusted while the tests were being written, and a test that raised false alarms was made to abstain when it has few cases. The worlds with these seeds are therefore not entirely fresh; other seeds can be tried by changing `--worlds`.
- Authors, submitter and record are always known here. In reality pages, for example, are stated only by some, and perhaps not by typical ones.
