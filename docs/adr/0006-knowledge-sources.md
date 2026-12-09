# 0006 Knowledge sources: policy, fetching, extraction ports

Date: 2026-12-09
Status: accepted

## Context

Milestone M7 needs the agent to learn from serious sources without becoming a channel for
untrusted text, a scraper, or a store of other people's papers (docs/07-knowledge.md, decision
D10). At the time of building: no web-search provider is configured, no language model is
available in the build environment, and no PDF library is installed (`pyproject.toml` could not
be changed in this session).

External facts checked on 2026-12-09:

- **arXiv API user manual**, https://info.arxiv.org/help/api/user-manual.html: the query
  endpoint is `export.arxiv.org/api/query` (the manual shows both `http://` and `https://`);
  parameters `search_query`, `id_list`, `start`, `max_results`; the response is Atom 1.0;
  entry elements `id`, `title`, `summary`, `author/name`, `published`, `updated`,
  `arxiv:doi`, `arxiv:journal_ref`, `arxiv:primary_category`; errors come back as a feed with
  a single error entry; an identifier without `vN` returns the latest version; about three
  seconds between calls is asked for.
- **arXiv API terms of use**, https://info.arxiv.org/help/api/tou.html: no more than one request
  every three seconds over a single connection, for all machines under one's control;
  descriptive metadata (title, abstract, authors, identifiers, classification) is CC0 and may
  be stored and transformed; e-prints remain under their own licences and must not be stored
  and re-served without permission; link to the abstract page. The page states no required
  User-Agent and no required attribution text.
- **Bibliographic references of the ten seed cards** (authors, title, journal, DOI) against
  OpenAlex through the reference-lookup tool; abstracts of three of them through the OpenAlex
  API (`api.openalex.org/works/doi:...`). Volume and page numbers were not recorded on the
  cards.

Not checked: the terms of use or robots files of any other venue in the default policy. No
live request was made to arXiv or to any listed venue from this code; the fetchers are tested
against mocked HTTP only.

## Decision

Sources are admitted by an editable allow-list, fetched by narrow adapters behind ports, and
turned into cards by an extraction model that has no tools; where a capability is missing
(search, model, PDF text) the port exists and the default implementation says so instead of
improvising.

- **Policy.** `src/quantlab/knowledge/source_policy.yaml` is the packaged default, marked
  "default, to be reviewed by the user". A copy at `<home>/source_policy.yaml` replaces it
  (`quantlab knowledge policy --init`). User blocks and tier changes are logged in the database
  and applied on top. Tier A publisher platforms are listed with `auto_fetch: false`: they give
  a venue its tier for metadata, but nothing is downloaded from them; the user supplies a copy.
  SSRN is treated the same way until its terms are reviewed.
- **URL strictness.** Only `https`, default port, plain ASCII host names. Credentials in the
  authority, punycode labels, IP literals, backslashes and whitespace are refused, not
  interpreted. Excluded and blocked rules win over the allow-list. The policy is consulted
  before every request, including after each redirect, which the fetcher follows by hand.
- **URL fetcher** (`httpx`): User-Agent `quantlab-research`; robots.txt honoured (an unreadable
  robots file counts as "disallowed", a missing one as "allowed"); five seconds between
  requests to one host by default; 20 MB cap; text, HTML and PDF content types only; no
  cookies, no credentials, `trust_env=False` (no `.netrc`, no proxy variables); HTTP 401, 402
  and 403 are reported as a login or payment wall and never worked around.
- **arXiv** is reached only through its API, one identifier per call, three seconds apart, over
  `https://export.arxiv.org/api/query`. Only metadata and the abstract are retrieved (CC0); the
  e-print is not downloaded. The card records `access: abstract_only` and links the abstract
  page. An `arxiv.org/abs/...` URL is converted to its identifier.
- **Local files** are tier D on the user's authority; if the user states an origin on an
  excluded venue the source carries a low-reliability flag.
- **Search** is a `SearchProvider` port with a `NullSearchProvider`. Discovery is by hand.
- **Extraction** is an `Extractor` port. `LLMExtractor` wraps a callable
  `complete(messages, *, response_schema)`; there is no tools parameter, and output that does
  not validate against the fixed schema is an error. `RuleBasedExtractor` is the fallback
  without a model: title, and authors, year and DOI when the fetcher's metadata has them; every
  content field stays empty and the card is `unreviewed`. The abstract is not copied into the
  card, because a card is a summary in our own words.
- **Untrusted text.** A deterministic screen for text addressed to an AI runs on the extracted
  text, the raw HTML and the fetcher's metadata before any model sees the document; a hit
  quarantines the document and the model is not called. The extractor's own flag and an echo of
  instruction-like text in its output also quarantine. The user releases or dismisses.
- **Copyright.** Documents are stored privately under `<home>/sources/<sha256>` (mode 0600) and
  are never returned by a tool, the CLI or search. Summary fields that reproduce twelve or more
  consecutive words of the source are blanked; one quotation of at most 40 words per source is
  allowed in a marked field.
- **PDF.** `PdfTextExtractor` is a port; the default raises "PDF text extraction needs an
  optional dependency (pypdf); not installed". A fetched PDF is stored and no card is drafted.

## Alternatives considered

- **Follow redirects in the HTTP client.** Simpler, but a redirect could leave the allow-list
  without the policy seeing it.
- **Fetch abstracts from publisher landing pages for tier A.** That is scraping sites whose
  terms were not reviewed; metadata from a bibliographic service or the user's own copy is the
  honest route.
- **Download arXiv PDFs.** Allowed for personal research use under the terms, but useless
  without a PDF text layer here, and it would store e-prints we cannot yet read.
- **Let the rule-based fallback guess a claim from the abstract.** It would produce cards that
  look extracted and are not. Empty fields are visible; plausible guesses are not.
- **Rely on the extraction model alone to flag injected instructions.** The model is the thing
  under attack; a deterministic tripwire in front of it costs little. It has false positives
  (a paper about prompt injection), which the user resolves.
- **Embeddings for retrieval.** Deferred as the design says: FTS5 first, embeddings only after
  measuring an improvement on an evaluation set.

## Consequences

- Nothing reaches a domain the user has not allowed, and tier A full text arrives only as the
  user's own copy, which is then recorded as tier D for that source. The venue tier can be set
  on the card by hand (logged).
- Until a model is configured, ingested cards carry bibliographic fields only. The extraction
  eval (`tests/eval/knowledge`) is skipped; only the rule-based floor is measured in the fast
  suite. Set `QUANTLAB_KNOWLEDGE_EXTRACTOR=package.module:factory` to run it.
- PDFs, which is most of the literature, cannot be read until `pypdf` (or another extractor) is
  added as an optional dependency and wired to the port. That is the first thing to revisit.
- `trust_env=False` means a user behind an HTTP proxy cannot fetch until proxy support is added
  explicitly.
- Robots handling is conservative and may refuse a site whose robots file is temporarily
  unavailable.
- Revisit when: a search provider is chosen; the user reviews the policy; arXiv changes its API
  or terms; a venue's terms are checked and allow, or forbid, automated access.
