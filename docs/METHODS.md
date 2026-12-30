# arxiv-trends: options, output and methods

The short introduction is in the [README](../README.md), the calibration in
[calibration/](../calibration/README.md).

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--category` | `quant-ph` | Any arXiv category |
| `--start` | `archive` | ISO date, or `archive` = arXiv's first month (Aug 1991) |
| `--end` | last full day in the data (US Eastern) | ISO date |
| `--listing` | `primary` | `primary`, `crosslist` or `all` (the API's `cat:` returns all three; filtering happens locally) |
| `--day` | `et` | `et` (US Eastern date), `utc`, or `arxiv-cycle` (14:00 ET cutoff, weekdays only) |
| `--control` | none | Second category processed the same way |
| `--window-days` | 365 | Extra rolling window, besides 7 and 30 days |
| `--stages` | all | Subset of `fetch,series,describe,seasonal,authors,events,report` |
| `--offline` | off | No API calls |
| `--cache-dir` / `--out-dir` | `cache/` / `output/<category>_<start>_<end>/` | Locations |
| `--contact` | `ARXIV_TRENDS_CONTACT`, else none | Your email address, sent to arXiv with every request so that they can reach you |
| `--bootstrap-n` | 200 | Block-bootstrap resamples for trend, growth and calendar intervals (0 = model-based intervals, faster) |
| `--max-harmonics` | 6 | Largest number of annual harmonics tried by cross-validation |
| `--events` | none | TOML (Python 3.11+) or JSON file of extra events; see `examples/events.example.toml` |
| `--events-mode` | `add` | `add` file events to the built-in ones, or `replace` them |
| `--placebo-n` | 200 | Placebo dates per event (fewer are used if fewer comparable dates exist) |
| `--event-sims` | 100 | Simulated series per event for false alarms and the smallest detectable effect (0 = skip) |
| `--event-robustness` / `--no-event-robustness` | on | The robustness grid behind the specification curve |
| `--candidates` | packaged list | TOML or JSON file of extra candidate dates for the growth-regime stage |
| `--candidates-mode` | `add` | `replace` uses only your file |
| `--regime-search START END` | 2021-01-01 auto | Window searched for the onset of a change in growth (`auto` = six months before the data end) |
| `--regime-sims` | 200 | Simulated no-change series that calibrate the growth-regime test |
| `--topic-analysis` | off | Also run the growth-regime analysis on title topic families |
| `--topics` | packaged list | Your own topic families (implies `--topic-analysis`) |
| `--figure-style` | `report` | `report`: wide (1800 px) and square (1080 px) figures whose titles state the finding; `paper`: one figure per result, serif type, panel letters, 300 dpi, title and notes moved to a `*.caption.txt` file |
| `--paper` | off | Also write the tables behind the written paper (`paper/tables`), its own set of figures (`paper/figures`, PDF at column size, no titles) and every quoted number as a LaTeX macro (`paper/numbers.tex`). The numbered figures are not affected. Redraw without repeating the analysis: `python -m arxiv_trends.paperfigs RUN_FOLDER` |

## Two sources, one cache

Papers come from the query API (`export.arxiv.org/api`). It does not name the
submitter, so a second source adds what only arXiv's bulk interface has
(OAI-PMH, format `arXivRaw`). Both are fetched in the same step, month by month,
with the same cache, refresh rule and checks; no abstract page is opened. An
existing cache stays valid: the next run without `--offline` fetches only the
records. Every paper in `data/papers.parquet` then has these extra columns:

| Column | Meaning |
| --- | --- |
| `submitter` | Name of the submitter's account (empty if unknown) |
| `n_versions` | Versions when fetched |
| `size_kb`, `source_type` | Size and type of the first version, as arXiv gives them |
| `abstract_words` | Words in the abstract; the text itself is not kept |
| `n_pages`, `n_figures` | If the authors' comment states them |
| `has_doi`, `has_journal_ref` | Whether a publication is recorded |
| `license` | For example `by/4.0` |

With `--paper` they also give `records.csv` (a typical paper, year by year) and the
tests below.

## Tests of the submitter and the record

`experiments.py` asks five questions with ten measured quantities. What was expected
of each is written in its table `EXPECTED`; of revisions, no direction is. Every quantity is compared with how much
it used to vary in earlier, uneventful periods, and the p-values are corrected for the
number of tests (Benjamini and Hochberg, 5%).

| Question | Figure | Table |
| --- | --- | --- |
| Do people stop at two submissions a month? Do co-authors submit for those above the cap? | `cap` | `test_pile_up`, `test_handover` |
| Do people active in 2021-2023 write more than their earlier selves, as earlier generations did not? | `hands` | `test_same_person`, `test_breadth` |
| Does growth come from more submitters or from more papers each? Who submits? | `hands`, `pens` | `test_pens` |
| Has the paper changed: pages, abstract, revisions? | `buckets` | `test_buckets` |
| The same for cross-listed papers of other categories, predicted in `PREDICTIONS.md` before they were looked at | `buckets` (grey) | `test_elsewhere`, `test_predicted` |

The self-explanatory versions, with the finding as title, are figures 22-26 in
`figures/`; they are made in every run once the records are there. The figures in the
table are the plain versions for the paper (`--paper`).

Months in which more than 5% of the papers lack a record are left out, and a test that
needs them says `not enough data`; `tables/record_coverage.csv` shows which months.

`tables/test*.csv` holds the results; `tests.csv` has one row for each quantity: the value, what is usual, the
p-value and a reading (`as expected`, `the opposite`, `changed` where no direction was expected, `no clear change`, `not enough
data`). Draft captions are in `paper/captions.tex`. No table contains a name.

## Calibration

    python arxiv-trends.pyz calibrate --worlds 20 --onset-sims 400 --out calibration

runs the tests on invented archives, and the search for the date of the change on
invented series with a known date. No real data and no network are needed. It writes
`README.md` (every assumption with its value and meaning, every planted effect, the
results and their limits), `worlds.csv` (each test of each world), `summary.csv`,
`onset.csv` and `calibration.pdf`. The assumptions are the dataclasses at the top of
`calibration.py`; the report is printed from them, so the two cannot disagree. A finished
copy is in `calibration/`.

## How it treats the arXiv API

* One request every 3 s at most, one connection, including retries (backoff 3, 6, 12, 24 s).
  The client refuses a shorter interval.
* The interval holds across both interfaces, and a `Retry-After` from arXiv is obeyed.
* 2,000 results per request (the documented maximum).
* `submittedDate` in the documented `YYYYMMDDHHMM` GMT format. Each month is queried up to
  00:00 of the next month, so no boundary minute is lost; duplicates are removed by identifier.
* Every month is checked: distinct papers received must equal `totalResults`. Empty pages
  mid-query are retried; a persistent mismatch is re-fetched once, then flagged.
* **Cache refresh at most once a day.** A month is final once it was fetched, completely, at
  least 7 days after it ended. Other months are re-fetched only if their last fetch is over
  24 hours old. Empty months are cached too.
* Development and tests make **no** live requests: they run against a local fake server
  (`tests/fakearxiv.py`) that serves synthetic data in arXiv's Atom format.

## Output folder

```
output/<category>_<start>_<end>/
  data/papers.parquet           one row per paper in range (all listings), with its day
  data/daily.csv                selected listing: papers, author slots, solo papers,
                                cs-listed papers, rolling sums and means, provisional flag
  data/monthly_by_listing.csv   UTC-month counts for primary / crosslist / all
  data/fetch_status.csv         what happened to each month this run
  data/reference_totals.csv     comparison with known monthly totals (if any in range)
  tables/weekday_structure.csv  8-week weekday averages, weekend/weekday ratio (model-free)
  tables/seasonal_components.csv  per day: expected, trend (+ 95% band), seasonal, weekday,
                                annual, holiday and deadline factors, adjusted count, growth
                                rate (+ band), overdispersion, quantile residual, MSTL trend
  tables/model_selection.csv    cross-validation of annual harmonics and weekday variant
  tables/weekday_profile.csv    weekday factors by year
  tables/annual_profile.csv     annual factor by day of year, per 5-year period
  tables/calendar_effects.csv   Christmas, Easter and deadline effects with intervals
  tables/outliers.csv           outlier episodes with excess papers and top title words
  tables/recurring_anomalies.csv  spikes recurring near the same date (deadline candidates)
  tables/seasonal_summary.json  settings chosen, checks, dispersion by era
  figures/01..06[_square].png/.pdf  headline, weekly rhythm, decomposition, calendar
                                effects, growth, diagnostics (wide 1800 px and square 1080 px)
  tables/authorship_monthly.csv  monthly, trailing 12 months: papers, author slots, active
                                authors, papers per author, mean team size, solo share,
                                newcomers, departures, and the exact growth split (dlog_*)
  tables/authorship_monthly_strict_names.csv  same with full-first-name matching
  tables/authorship_quarterly.csv  top-1% share, Gini, co-authors per author, largest group
  tables/new_pairings_monthly.csv  share of papers with a new author pairing (5-year memory)
  tables/author_cohorts.csv     retention and papers per member by year of first paper
  tables/team_size_model.csv    modelled mean team size and size-group shares with 95% bands
  tables/team_size_percentiles.csv  empirical 10/25/50/75/90th percentiles, trailing 12 months
  tables/team_size_shares_quarterly.csv, papers_by_team_size_yearly.csv,
  tables/weekend_share_by_team_size.csv, tables/authorship_summary.json
  figures/07..13                team-size heatmap, percentiles, shares, growth by team size,
                                growth split, community and cohorts, concentration and network
  tables/active_authors_by_generation.csv  active authors per year by year of first paper
  tables/christmas_*.csv, figures/27  the days around Christmas against earlier years
  figures/14..17                event counterfactuals (excess shaded), event screen against
                                placebo dates, break dates, one specification curve per event
  report.md                     key numbers, event verdicts, checks, links to every output
  flags.csv                     items for a human look (missing months, long author lists,
                                collaboration names, strong outlier episodes, model checks,
                                name-matching sensitivity)
  run_manifest.json             arguments, package versions, data hash, stages run/skipped
  run.log
```

### Paper table fields

`base_id`, `version`, `published` (first version, UTC), `updated`, `title`, `authors`
(ordered list), `n_authors`, `n_person_authors` (excluding entries like
"... Collaboration"), `is_collaboration`, `primary_category`, `categories`, `is_primary`,
`has_cs_listing`, `day`.

## The descriptive model

Daily counts are modelled as negative binomial with a log link:
trend (penalised cubic spline, smoothness chosen by AIC) × weekday effects (fixed or
drifting over time) × annual cycle (Fourier terms whose strength may drift) × one factor
per day of 20 Dec–6 Jan and of Easter × shared bands around conference deadlines.
Overdispersion is estimated per ~2-year era. The number of annual harmonics and the
weekday variant are chosen by blocked cross-validation that holds out every 4-week block
once, inside the history (never by forecasting). Seasonal factors are scaled to average 1
in every year, so the trend and adjusted counts are in real papers per day. Intervals
come from a moving-block bootstrap (28-day blocks). An independent MSTL decomposition is
run as a cross-check. Terms that a short range cannot support are switched off with a
logged reason; ranges under 8 weeks skip the model and get a simple headline figure.
Figures use the bundled Inter font (OFL, see `src/arxiv_trends/fonts/LICENSE-Inter.txt`).

## Authorship

Authors are matched by approximate name keys: initial + surname (main) and full first
name + surname (check). Entries naming a group ("... Collaboration") are not people.
Every measure is a curve over time: monthly over trailing 12-month windows (active
authors, newcomers after a 3-year warm-up, departures censored in the last 2 years,
papers per author, solo share), quarterly for concentration and the collaboration
network (papers with more than 50 authors left out of network measures). Paper growth is
split exactly: log papers = log people + log papers-per-person − log authors-per-paper.
Team size is modelled as negative binomial with a spline mean and era-wise spread
(bands from 200 parameter draws). Needs at least 12 months and 200 papers.

## Event screening

*This stage asks about one given date at a time and describes each event as a broken line.
It is an exploratory screen and no part of the paper, whose date comes only from the smooth
curves of "When growth changed" below.*

**Events.** Built in: COVID-19 (2020-03-11, `pulse`), ChatGPT (2022-11-30, `ramp`, GPT-4 date
as sensitivity), agentic AI (date estimated within 2025-06..2026-09, `slope`) and the arXiv
per-submitter cap (2026-10-01, `step`). Add or replace them with a file
(`examples/events.example.toml`). Each event declares its expected character:

| Shape | Signature on expected submissions | Estimated extra |
| --- | --- | --- |
| `step` | lasting level shift from the date | — |
| `slope` | change in the growth rate from the date | — |
| `ramp` | level shift phased in over a width | width, from `ramp_months` |
| `pulse` | bump that decays with a half-life | half-life, from `half_life_months` |
| `break` | step and slope together | — |

Optional keys: `alternatives` (other shapes to compare by AIC), `pre_years`, `post_months`
(excess window), `fit_extra_months` (fit beyond it to pin down the trend), `min_post_days`,
`sensitivity_dates`, `outcomes` (`papers`, `weekend_share`, `solo_share`, `cs_share`,
`crosslist_share`, `team_size`), `label`, `note`. Give `search = [start, end]` instead of
`date` to have the date estimated.

**Methods** (all automatic, every range):
1. *Before/after model* on weekly totals in a local window: quadratic log trend, annual
   harmonics, holiday weeks, the event shape and any other event in the window as a nuisance
   term; negative binomial with Newey–West (HAC) standard errors. Ramp widths and pulse
   half-lives are averaged over their grid with likelihood weights. Every shape is summarised
   as the **excess**: (with − without) / without over the post window, in %.
2. *Forecast* of what would have happened: straight-line trend fitted on the 3 and 5 years
   before, forecast with parameter and count uncertainty.
3. *Break dates chosen by the data*: forward selection of slope changes and level steps on
   monthly totals of the last 15 years, penalised for correlated data (steps cost 1.5× more).
4. *Calibration*: placebo dates (same statistic at comparable dates with no event → empirical
   p), simulated series with the fitted correlation (false-alarm rate, smallest detectable
   effect at 80% power, and **calibrated intervals** widened by the simulated critical value),
   and a robustness grid (date ±3 months × daily/weekly/monthly × 3/5-year window ×
   quadratic/linear trend × outliers kept/dropped × primary/all listings × ET/UTC days).
5. *Secondary outcomes* with placebo p-values, Holm-corrected. A share with fewer than 200
   cases in the window (computer science in hep-th, say) is left out: it cannot carry the model.

Verdicts use fixed wording: "unusual relative to placebo dates" (placebo p < 0.05), "not
distinguishable from ordinary variation", "insufficient data", "not in range", "no break
supported by the data". Nothing in the output says "caused".

**Tested on simulated data** with each event injected with its assumed signature: the
pulse, ramp and step are recovered within their intervals, the searched slope change is dated
within about three months, and a dated non-event stays unflagged. Hardest case: two events in
the last year of data (agentic slope, then the cap) partly absorb each other; the tables
report the low power (smallest detectable effect, false-alarm rate) for exactly this reason.

Outputs: `tables/events_summary.csv` (one row per event), `event_shapes.csv`,
`event_forecasts.csv`, `event_placebos.csv`, `event_secondary_outcomes.csv`,
`event_robustness.csv`, `event_date_search.csv`, `event_sensitivity_dates.csv`,
`break_dates.csv`, `events_summary.json`; figures 14 (counterfactuals), 15 (screen vs
placebos), 16 (break dates and date profile), 17 (specification curve). A full screen of the
four built-in events with default settings takes about a minute.

## Tables behind the paper (`--paper`)

Writes `paper/tables/`: what drove growth in each era (people, papers per
person, team size), who wrote the added papers (first-timers, single authors,
established teams), papers above the 2016-2023 trend by team size, new
co-author pairs, Christmas, papers per announcement, and the weight of onsets
before each candidate date with its robustness. Twelve-month windows end on
the last day of the data.

## When growth changed

The `regimes` stage asks when the *growth rate* changed, without assuming a
date. On weekly counts (two- or four-weekly when counts are small) it fits a
log-linear trend with two annual harmonics and the Christmas share, with
COVID-19 (a pulse from 11 March 2020) and the arXiv submission cap (a step from 1 October 2026) as known nuisances, and compares:
no change with two *smooth* changes of the growth rate: a sigmoid from the old
rate to a new one, and a bend from constant to steadily rising growth. Both
have a width (3 to 48 months from a tenth to nine tenths), so no sudden jump
is assumed. The onset is the time at which growth stands five percentage
points a year above its old rate; it is averaged over all curves by fit
(median, central 50% and 95%), a second turn is tested, and two QIP arXiv
deadlines (October 2025 and 2026) have their own terms in quant-ph; simulated series with no change (autocorrelated noise, 200 by
default, `--regime-sims`) give the false-alarm rate and the critical value.
The search window defaults to 2021 to six months before the data end
(`--regime-search START END`, `auto` for the end).

The same analysis runs on team-size groups counted in people (single author,
2–5, 6+; collaboration-name papers apart), and the yearly productivity table
counts active authors, newcomers and papers per author with strict name keys.

**Candidate dates** ship with the package (`data/candidates.toml`): model and
tool releases, arXiv and journal policies, field events such as Nobel prizes
and the International Year of Quantum, each with a source and a scope (all
categories, one archive, or a title topic). The report lists those that fall
inside the onset range and says plainly that the data cannot tell them apart.
Add your own with `--candidates file.toml` (`--candidates-mode replace` to use
only yours):

```toml
[[candidate]]
date = 2027-03-01
name = "Some release"
kind = "ai_model"          # ai_model, ai_tool, ai_policy, field, policy, global
scope = "all"              # or "quant-ph", "cs", "topic:error correction"
source = "https://…"
```

**Topics** are off by default. `--topic-analysis` repeats the analysis on title
topic families (`data/topics.toml`; your own with `--topics file.toml`) and adds
figure 21.

**Control** (`--control hep-ex`): its own figures go to
`control/<category>/figures/` (its growth-regime figure and the contrast,
figure 20), so the main `figures/` folder stays about the main category.

Figures: 18 (growth regime: fit, earlier growth continued, onset range,
candidate ticks, growth-rate panel) and 19 (team-size groups, onsets with
ranges, papers per active author).

Tables: `growth_regimes.csv`, `growth_regime_curves.csv`,
`growth_regime_profiles.csv`, `productivity_yearly.csv`,
`team_size_groups_quarterly.csv`, `candidate_dates.csv` (and
`topics_quarterly.csv` with topics).

**The last day.** arXiv shows a paper once it is announced, and every announcement ends at a
14:00 US Eastern cut-off. The day of the last visible paper is therefore cut short, and all days before
it are full, however few papers a holiday brings. The analysis ends with the last full day.
Submitters and versions come from a second source that may reach less far; the tests that
need them end where at least 95% of a day's papers have a known submitter.

**Christmas** (figure 27, `christmas_*.csv`). The papers of 24 to 31 December, or as far as
the latest year goes, are compared with the pace of 3 November to 15 December of the same year,
weekday by weekday and without Thanksgiving. The latest year is tested against
the pooled level of up to twenty years before. Its uncertainty is that of counting, times a
factor estimated from the scatter between the earlier years. A second comparison uses only the
years in which Christmas fell on the same weekday, since the calendar decides whether a weekend follows it.

## Figures

**One set of colour roles.** Blue is the estimate a sentence is about; grey is
observed data; a dashed ink line is "what would have happened"; orange is a
forecast or second method; ordered groups (team sizes, periods) use one hue
from light to dark. Events appear as small glyphs drawn in their declared
shape (step, ramp, pulse, slope, break) above the first panel, with a faint
tick through every panel. Log axes say so and carry a "doubling every N years"
guide. Dates follow one rule: ticks every year up to 3 years, every 2 up to
10, every 5 beyond.

**Paper mode** (`--figure-style paper`) redraws every figure on a 9 × 5.4 in
canvas for a 7 in column, in a serif face, with (a), (b) panel letters and the
finding, subtitle and data line written to `<figure>.caption.txt`.

## Tests

```bash
python -m pytest -q        # needs pytest; makes no live arXiv requests
```

## Developer note

Files shipped inside the package (fonts, default tables) are read only through
`arxiv_trends.resources`, never via `__file__`, so they also work from the `.pyz`.
