"""A local stand-in for the arXiv API: a synthetic corpus served as Atom XML
in the same format as export.arxiv.org, so the client is tested without any
live requests."""

from __future__ import annotations

import gzip
import re
import threading
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.sax.saxutils import escape

import numpy as np

ATOM_HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<feed xmlns="http://www.w3.org/2005/Atom" '
             'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" '
             'xmlns:arxiv="http://arxiv.org/schemas/atom">\n'
             '<title type="html">ArXiv Query</title>\n'
             '<opensearch:totalResults>{total}</opensearch:totalResults>\n'
             '<opensearch:startIndex>{start}</opensearch:startIndex>\n'
             '<opensearch:itemsPerPage>{per}</opensearch:itemsPerPage>\n')


@dataclass
class Paper:
    arxiv_id: str              # with version, e.g. "2604.01234v2" or "quant-ph/9701001v1"
    published: datetime
    updated: datetime
    title: str
    authors: list[str]
    primary: str
    categories: list[str]

    @property
    def base(self) -> str:
        return self.arxiv_id.rsplit("v", 1)[0]

    def raw(self) -> str:
        """The same paper as OAI-PMH ``arXivRaw``; submitted by its last author."""
        n = int(self.arxiv_id.rsplit("v", 1)[1])
        day = lambda t: t.strftime("%a, %d %b %Y %H:%M:%S GMT")
        ver = "".join(f'<version version="v{i + 1}"><date>{day(self.published if i == 0 else self.updated)}</date>'
                      f"<size>{100 + i}kb</size><source_type>D</source_type></version>" for i in range(n))
        return (f"<record><header><identifier>oai:arXiv.org:{self.base}</identifier><datestamp>{self.updated:%Y-%m-%d}</datestamp>"
                f'<setSpec>physics:quant-ph</setSpec></header><metadata><arXivRaw xmlns="http://arxiv.org/OAI/arXivRaw/">'
                f"<id>{self.base}</id><submitter>{escape(self.authors[-1])}</submitter>{ver}<title>{escape(self.title)}</title>"
                f"<authors>{escape(', '.join(self.authors))}</authors><categories>{' '.join(self.categories)}</categories>"
                "<comments>5+3 pages, 4 figures</comments><doi>10.1/x</doi>"
                "<license>http://creativecommons.org/licenses/by/4.0/</license><abstract> two  words </abstract>"
                "</arXivRaw></metadata></record>")

    def entry(self) -> str:
        cats = "".join(f'<category term="{c}" scheme="http://arxiv.org/schemas/atom"/>' for c in self.categories)
        auth = "".join(f"<author><name>{escape(a)}</name></author>" for a in self.authors)
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        return (f"<entry><id>http://arxiv.org/abs/{self.arxiv_id}</id>"
                f"<updated>{self.updated.strftime(fmt)}</updated>"
                f"<published>{self.published.strftime(fmt)}</published>"
                f"<title>{escape(self.title)}</title><summary>  abstract  </summary>{auth}"
                f'<arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="{self.primary}" '
                f'scheme="http://arxiv.org/schemas/atom"/>{cats}</entry>\n')


def synthetic_corpus(start: datetime, end: datetime, per_day: float = 6.0, seed: int = 1,
                     category: str = "quant-ph") -> list[Paper]:
    rng = np.random.default_rng(seed)
    papers, seq = [], {}
    others = ["cond-mat.mes-hall", "physics.optics", "cs.ET", "math-ph", "hep-th"]
    day = start
    while day < end:
        weekday_factor = 0.4 if day.weekday() >= 5 else 1.2
        for _ in range(rng.poisson(per_day * weekday_factor)):
            pub = day + timedelta(seconds=int(rng.integers(0, 86400)))
            if pub.year < 2007 or (pub.year == 2007 and pub.month < 4):
                key = f"{category}/{pub:%y%m}"
                seq[key] = seq.get(key, 0) + 1
                base = f"{key}{seq[key]:03d}"
            else:
                key = f"{pub:%y%m}"
                seq[key] = seq.get(key, 0) + 1
                base = f"{key}.{seq[key]:05d}"
            nver = int(rng.integers(1, 4))
            cross = rng.random() < 0.3
            primary = str(rng.choice(others)) if cross else category
            cats = list(dict.fromkeys([primary, category] + ([str(rng.choice(others))] if rng.random() < .3 else [])))
            n_auth = int(rng.geometric(0.3))
            authors = [f"Author {chr(65 + i % 26)}{i} Person" for i in range(n_auth)]
            if rng.random() < 0.02:
                authors.append("Big Detector Collaboration")
            papers.append(Paper(f"{base}v{nver}", pub, pub + timedelta(days=float(rng.exponential(30) * (nver - 1))),
                                f"Synthetic paper   on\n topic {len(papers)}", authors, primary, cats))
        day += timedelta(days=1)
    return papers


_QRE = re.compile(r"cat:(\S+) AND submittedDate:\[(\d{12}) TO (\d{12})\]")


@dataclass
class FakeArxiv:
    corpus: list[Paper]
    glitch_empty_once: set[int] = field(default_factory=set)   # offsets that return empty once
    underreport: int = 0                                         # drop N entries silently (always)
    requests: list[dict] = field(default_factory=list)
    user_agents: list[str] = field(default_factory=list)
    oai_requests: list[dict] = field(default_factory=list)

    def respond(self, params: dict) -> bytes:
        q = params["search_query"]
        m = _QRE.fullmatch(q)
        if not m:
            return (ATOM_HEAD.format(total=1, start=0, per=1) +
                    "<entry><id>http://arxiv.org/api/errors</id><title>Error</title>"
                    "<summary>malformed query</summary></entry></feed>").encode()
        cat, lo, hi = m.groups()
        lo = datetime.strptime(lo, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        hi = datetime.strptime(hi, "%Y%m%d%H%M").replace(tzinfo=timezone.utc) + timedelta(seconds=59)
        hits = sorted((p for p in self.corpus if cat in p.categories and lo <= p.published <= hi),
                      key=lambda p: (p.published, p.arxiv_id))
        start, per = int(params.get("start", 0)), int(params.get("max_results", 10))
        page = hits[start:start + per]
        if self.underreport and start + per >= len(hits):
            page = page[:max(0, len(page) - self.underreport)]
        if start in self.glitch_empty_once:
            self.glitch_empty_once.discard(start)
            page = []
        return (ATOM_HEAD.format(total=len(hits), start=start, per=len(page))
                + "".join(p.entry() for p in page) + "</feed>").encode()


    def respond_oai(self, params: dict, per: int = 40) -> bytes:
        self.oai_requests.append(params)
        lo, hi, at = (params["resumptionToken"].split("|") if "resumptionToken" in params
                      else (params["from"], params.get("until", "9999"), "0"))
        hits = sorted((p for p in self.corpus if lo <= f"{p.updated:%Y-%m-%d}" <= hi), key=lambda p: p.arxiv_id)
        head = '<?xml version="1.0" encoding="UTF-8"?><OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">'
        # As strict as arXiv: no date before its first record, none in the future.
        wrong = ("start date too early" if lo < "2005-09-16" else
                 "until date too late" if "until" in params and hi > f"{datetime.now(timezone.utc):%Y-%m-%d}" else "")
        if wrong:
            return (head + f'<error code="badArgument">{wrong}</error></OAI-PMH>').encode()
        if not hits:
            return (head + '<error code="noRecordsMatch"/></OAI-PMH>').encode()
        end = int(at) + per
        token = f"<resumptionToken>{lo}|{hi}|{end}</resumptionToken>" if end < len(hits) else "<resumptionToken/>"
        return (head + "<ListRecords>" + "".join(p.raw() for p in hits[int(at):end]) + token + "</ListRecords></OAI-PMH>").encode()


class FakeServer:
    def __init__(self, fake: FakeArxiv):
        self.fake = fake
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                params = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
                outer.fake.user_agents.append(self.headers.get("User-Agent", ""))
                if parsed.path == "/oai":
                    body = gzip.compress(outer.fake.respond_oai(params))
                else:
                    outer.fake.requests.append(params)
                    body = outer.fake.respond(params)
                self.send_response(200)
                self.send_header("Content-Type", "application/atom+xml")
                if parsed.path == "/oai":
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/api/query"

    @property
    def oai_url(self) -> str:
        return self.url.replace("/api/query", "/oai")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
