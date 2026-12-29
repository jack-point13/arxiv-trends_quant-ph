# arxiv-trends

How many papers appear in an arXiv category, who writes them, and when did that change?
One command downloads the metadata of a category (default `quant-ph`), analyses them and
writes a report with figures that explain themselves. It is the program behind

> J. Czartowski, *30 years of arXiv:quant-ph, or the Sorcerer's Apprentice* (2026).

![When growth changed](docs/img/18_growth_regime.png)

![The same people, before and after](docs/img/23_same_people.png)

The program contains no AI and does not try to detect any. It counts papers, names, dates
and lengths.

## Quick start

Python 3.11 or newer.

```bash
git clone https://github.com/jack-point13/arxiv-trends_quant-ph
cd arxiv-trends
pip install .
arxiv-trends            # the whole history of quant-ph
```

arXiv likes to be able to reach whoever sends many requests. To give your address, set the
environment variable `ARXIV_TRENDS_CONTACT` or use `--contact`.

The first run downloads the whole category at the pace arXiv allows, which can take an hour or
more. Everything is cached: later runs fetch only what is new, and at most once a day. The
report is `output/<category>_<start>_<end>/report.md`, with the figures next to it.

Nothing has to be installed if the packages listed in `pyproject.toml` are there: use
`python run_arxiv_trends.py`, or build a single file that runs anywhere with
`python tools/build_pyz.py`.

```bash
arxiv-trends --category hep-th                  # another category
arxiv-trends --control hep-ex                   # with a second one for comparison
arxiv-trends --start 2016-01-01 --offline       # from the cache only
arxiv-trends --help
```

## The figures and numbers of the paper

```bash
arxiv-trends --end 2026-12-27 --control hep-ex --paper
```

writes `paper/figures`, `paper/tables` and `paper/numbers.tex` in the output folder: every
figure of the paper and every number it quotes from the data. arXiv corrects its records now
and then, so a later download may differ in the last digit.

What was expected of papers that had not been looked at yet, and of those of 2027, is written
down with its date in [PREDICTIONS.md](PREDICTIONS.md).

## What it answers

| Question                                                            | Figures |
| ------------------------------------------------------------------- | ------- |
| How many papers, with weekdays, holidays and deadlines taken out?   | 01-06   |
| More people, more papers each, or smaller teams?                    | 07-13   |
| When did the growth rate change, and how sure is that?              | 18-20   |
| Is the limit of two submissions a month obeyed, and does it matter? | 22      |
| Do the same people write more than before?                          | 23, 24  |
| Have the papers themselves changed?                                 | 25      |
| Which of these changes go beyond ordinary variation?                | 26      |
| Was this Christmas like the others?                                 | 27      |

Every option, output file and method is described in [docs/METHODS.md](docs/METHODS.md). The
tests were tried on invented archives with known changes, see
[calibration/](calibration/README.md).

## Good manners

* **arXiv.** At most one request every three seconds, over one connection, and no abstract page
  is opened. Months that are complete are not asked for again. Please do not loosen this.
* **People.** The metadata contain the names of authors and submitters. They are used only to
  count. No table or figure of results contains one, and the cache is kept out of version
  control. Please do not publish it, and do not use this program to single anybody out.

## Limits

A name stands for a person, which merges some people and splits others. Only accepted papers are
seen. A date can fit a cause without proving it.

## Development

```bash
pip install -e ".[test]"
python -m pytest -q     # no live requests: a local stand-in plays arXiv
```

## Licence

MIT, see [LICENSE](LICENSE). The fonts Inter and EB Garfuseramond come under
their own open licences, see `src/arxiv_trends/fonts/`. The program was written with Claude
(Anthropic) under the direction of the author. Thank you to arXiv for use of its open access
interoperability.
