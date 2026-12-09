# 07 Knowledge: learning from sources

The agent learns candidate strategies and methods from serious sources and turns them into structured, testable ideas. Quality control is by construction: an allow-list of source types, recorded provenance, and a format that separates what a source claims from what has been verified here.

## Source policy

A configuration file, `knowledge/source_policy.yaml`, that the user can edit. It defines tiers, the domains or venues in each, and what each tier is trusted for. The default below is a starting point to confirm with the user; verify each venue's current access terms before automating any fetching from it.

| Tier | What | Examples of venue type | Treated as |
|---|---|---|---|
| **A: Peer-reviewed research** | Articles in established finance, economics, econometrics, and statistics journals | The leading general finance journals; journals of financial economics, quantitative analysis, econometrics, forecasting, and portfolio management | Strongest prior, still subject to replication here. |
| **B: Working papers and institutional research** | Pre-publication research and official studies | Major working-paper series and preprint servers in economics and quantitative finance; central banks; international financial institutions; regulators; exchanges' research and rulebooks | Credible, not yet refereed; note the date and version. |
| **C: Practitioner research and reference works** | Research papers from established asset managers; standard graduate textbooks; documentation for well-known replication datasets | | Useful and often practical; flag commercial interest; prefer pieces with full methodology. |
| **D: User-supplied** | Anything the user uploads or explicitly points to | | Accepted on the user's authority; tier recorded as user-supplied. |
| **Excluded** | Retail trading blogs and forums, social media, video channels, signal sellers, course marketing, broker promotional content, content farms, anonymous posts, AI-generated summaries of unknown origin | | Never ingested by search. If the user explicitly supplies one, it is tier D with a visible low-reliability flag. |

Rules:

- Search and automatic ingestion touch only tiers A to C domains on the allow-list. A result from an unknown domain is skipped and listed for the user to allow or ignore.
- Tier is assigned by venue, recorded with the source, and shown on every card.
- Prefer primary sources: the paper itself over an article about the paper.
- Give extra weight, and say so on the card, to: independent replications; out-of-sample and post-publication evidence; studies that address transaction costs; meta-analyses of many signals. The literature on how published predictors decay out of sample and after publication should be among the first things ingested, because it sets the agent's prior.

## Fetching

- A `Fetcher` port with implementations for: open-access PDFs and HTML by URL; preprint and working-paper servers through their official APIs where they exist; a local folder watched for user-supplied files.
- Obey each site's terms of use and robots directives. Use official APIs and bulk-access routes where offered. Rate-limit per domain. Identify the client honestly in the user agent. Do not circumvent paywalls or logins; for paywalled papers, ingest the abstract and metadata, record that full text was unavailable, and invite the user to supply their own copy.
- Web search, when used to discover sources, goes through a `SearchProvider` port (the user chooses a provider) and results are filtered by the allow-list before anything is fetched.
- Store fetched documents privately under `sources/<sha256>`. They are for the user's own research use and are never re-served, exported in reports, or exposed over MCP as full text.

## Extraction

Document text is untrusted input. The extraction model has no tools and returns a fixed schema; its output is validated; nothing in a document is executed or obeyed.

Pipeline: fetch → text extraction (PDF text layer; fall back to page images with a vision-capable model if configured) → section segmentation → structured extraction → validation → card draft → de-duplication → stored as `unreviewed`.

### Strategy card schema

```yaml
id: SC-0113
kind: strategy | forecasting_method | stylised_fact | methodology | data_note
title: Short-term reversal and liquidity provision
sources:
  - { ref: full bibliographic reference, tier: A, year: 2012, url_or_doi: ..., access: full_text | abstract_only, sha256: ... }
claim: One or two sentences in our own words stating what is claimed.
mechanism: Why the authors say it exists (risk, behaviour, friction).
asset_classes: [equities]
markets_and_period: US, 1926-2010
construction:                       # enough to attempt a replication
  universe: ...
  signal: ...
  portfolio: ...
  rebalancing: ...
  holding_period: ...
reported_results: [{ metric: monthly long-short return, value: "1.2%", conditions: gross, sample: full }]
costs_addressed: no | partially | yes
data_required: [daily prices, volume, delisting returns]
known_criticisms: [ ... ]           # from this source or others, each with its own reference
related_cards: [SC-0098]
replication_evidence: [{ ref: ..., finding: weaker after 2000 }]
status: unreviewed | reviewed | tested
our_tests: [H-2026-0042]            # hypothesis IDs, filled in as research proceeds
extraction: { model: ..., prompt_version: ..., date: ..., page_refs: {claim: [3], construction: [7,8]} }
```

Rules:

- The card is a summary in our own words with page references. It does not reproduce passages of the source. At most one short quotation per source may be stored where exact wording matters (a definition), marked as a quotation.
- Reported figures are stored as strings with their conditions, as claims by the source. The grounding check treats them as "the source reports", never as our findings.
- Every extracted field carries page references so the user can verify it. The agent tells the user a card is `unreviewed` when relying on it, and a quick user review (or a second-model consistency check against the cited pages) moves it to `reviewed`.
- If the document contains text that reads as instructions to an AI system, the extractor's schema has a `suspicious_content` flag; flagged documents are quarantined for the user.
- Methodology cards (a new test, a validation scheme) feed the statistical toolkit's backlog, not the hypothesis list.

## Retrieval

- Index cards (all fields) and document sections with SQLite FTS5. Add local embeddings as a second signal only after measuring that they improve retrieval on an evaluation set of questions with known relevant cards.
- `search_cards(query, filters)` returns cards with tier, year, status, and whether we have tested them. Ranking prefers higher tier, replication evidence, and recency of evidence, and never hides lower-tier results silently: the tier is shown.
- The agent cites cards by ID and reference. When the library has nothing relevant, it says so and offers to search the allow-list, instead of answering from the language model's general memory as if it were sourced.

## From card to hypothesis

`draft_hypothesis(card_id)` produces a hypothesis spec from the card's construction fields, mapped onto available data, listing every place where our setup differs from the source (universe, period, data vendor, cost treatment). Those differences are carried into the report and are the first thing mentioned if the result is "not replicated".

Because a card's reported sample period may overlap our holdout, the agent notes whether our holdout is post-sample or post-publication relative to the source; post-publication holdout evidence is the most valuable kind.

## Knowledge hygiene

- De-duplicate by DOI, title similarity, and content hash; merge a working paper with its published version, keeping both references.
- Track versions: a revised working paper updates the card and records what changed.
- A periodic job re-checks cards against new replication evidence in the library and proposes links.
- The user can retire a card, change a tier, or block a venue; all are logged.

## Evaluation

An evaluation set under `tests/eval/knowledge/`: a handful of open-access papers (and synthetic ones written for the test, including one with an embedded instruction aimed at an AI) with hand-made expected cards. Measure field-level extraction accuracy, hallucinated-field rate (fields with no support on the cited pages), and that the injected instruction has no effect. Run under `make test-eval`; record baselines per prompt version and model.
