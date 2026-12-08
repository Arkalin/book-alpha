# Build and publish a reviewed dual-library release

The ordinary `ingest_books.py --config ...` path still uses the configured
Docling/MinerU parser and tagger, including support for an empty remediation
library. Use `--build-plan` for the reviewed release path. Do not run an
experiment or touch market inputs to build or validate the libraries.

## Prepare a private preview

1. Install the project with `.[rag]` into the active Python 3.11 environment.
   Install Poppler (`pdfinfo`, `pdftotext`, `pdftoppm`, `pdftocairo`) for PDFs.
   For scanned PDF input use macOS Vision and the Swift command-line tools.
   Vision OCR tries Poppler at 180 then 270 DPI. If both attempts fail,
   a native PDFKit/CoreGraphics 270 DPI render is tried for that physical page.
   This fallback uses its own cache key and does not invalidate successful
   Poppler OCR entries.
2. Copy [the example plan](../configs/rag-build-plan.example.yaml) outside the
   checkout. Fill the exact allowlist and SHA-256 of each authorized source; the
   40-book release needs all 40 entries. Do not include data or run directories.
   Choose `epub` for native EPUB, `poppler` for usable PDF text layers, and
   `vision_ocr` for scanned PDFs. Set expected page/section counts from the
   inventory. Document any intentional blank or illustration-only units before
   publication. Build-plan paths are relative to the plan; source `relpath` is
   relative to the RAG config's `alpha_idea_raw_dir`.
3. Copy the RAG configuration to a private file. Set `alpha_idea_raw_dir` to
   the book root and `remediation_raw_dir` to the certified bundle's original
   Markdown root (as specified in its `rag-local.yaml`). Use two separate
   private index directories for preview and a different pair for publication.
   Keep the cache outside the checkout with mode `0700`. Enter the certified
   bundle directory and its pre-approved `hybrid.zip` digest in the plan. Do
   not rerun the certification bundle's build script.
4. Start the existing local model adapter and verify `/health` lists the
   certified E5 and rerank models. The tagging endpoint is not needed for
   `local_rules_v1`, `local_rules_v2`, or `local_rules_v3`. V1 remains available for replay.
   V2 composes local evidence into source-language mechanism and diagnostic cards
   and keeps its private annotation cache separate from V1. V3 starts with the
   V2 frames and adds a bilingual concept, predicate, and outcome matcher.
   V3 validates visible card text and keeps its own cache of acceptances and
   rejections. Where source inputs are unavailable, only explicitly listed
   daily proxies are eligible; the card describes the approximation.
   The ONNX adapter
   does not serve OpenAI chat completions.

```sh
"$bundle/.venv/bin/python" "$bundle/local_models.py" --port 18766
```

From a separate shell at the repository root, use the existing certified
model config and private RAG and build-plan paths:

```sh
export BOOKALPHA_LLM_CONFIG="$bundle/llm-local.yaml"
export BOOKALPHA_LOCAL_EMBED_URL=http://127.0.0.1:18766/passage
export BOOKALPHA_LOCAL_QUERY_EMBED_URL=http://127.0.0.1:18766/query
export BOOKALPHA_LOCAL_RERANK_URL=http://127.0.0.1:18766
python scripts/ingest_books.py --config "$PRIVATE/rag-preview.yaml" \
  --build-plan "$PRIVATE/build-plan.preview.yaml"
```

Preview returns a staged UUID and two archives. It does not write a current
pointer. Its manifest next to the alpha ZIP includes coverage, quarantined
counts, OCR diagnostics, normalized record content SHA and archive SHA values.
The private cache contains source text and annotation audit records. V2 records
original character spans, the use of the card, and any whitelisted proxy IDs
and daily fields; these are not public fields. Source fields in the card are
the inputs the author actually needs, not the fields used by a local proxy.
OCR retries
only missing/failed pages on rebuild and doesn't treat a JBIG2 warning as
success. Inspect rendering warnings; two Poppler renderers can both fail on
the same page. Poppler/Vision do not certify equations, tables, columns or
footnotes. A fallback heading such as “Physical pages 21-40” is not an original
chapter, and EPUB locators are not printed pages. Set top-level `ocr_workers: 2`
for two pages of the same book in parallel, or omit it for serial OCR. Each
page has its own scratch directory; page order and existing OCR cache keys
are unchanged.

## Lock acceptance before publication

Copy the model config for staging queries, changing only
`embedding.base_url_env` to `BOOKALPHA_LOCAL_QUERY_EMBED_URL` in the
`llm.embedding` section. Do not switch the build process's passage env var to
`/query`. The build queries its own staged UUID and will not read the existing
current pointer. The ZIP for remediation is copied byte-for-byte and verified
against the original certificate, sources, license and model metadata.

Preregister at least 20 alpha queries, covering both languages, all eight
families, direct/proxyable, negation, formula handling and OCR if applicable.
Use independently relevant source and card IDs, not the top hit generated by
the candidate index. For example, the `acceptance` section in the private plan
can look like this (expand the query list before making it strict):

```yaml
acceptance:
  query_model_config: llm-query.yaml
  remediation_queries_sha256: "<pre-approved SHA-256 of bundle/queries.yaml>"
  min_alpha_top5: 0.8
  alpha_queries:
    - id: price-trend-en
      query: "When does relative recent price strength carry forward?"
      language: en
      want_sources: ["example-title.epub"]
      factor_family: momentum
      transferability: direct
      slice: topic
  reviewed_cards: reviewed-cards.yaml
  reviewed_cards_sha256: "<SHA-256 of signed-off review file>"
```

For `slice: negation` or `slice: formula`, list independently checked
`want_chunk_ids` as well. Check the results and at least one visible card per
source against the actual page or EPUB locator; use a stratified sample across
languages, source types and mechanisms. The `reviewed-cards.yaml` structure:

```yaml
alpha_content_sha256: "<preview manifest's alpha_content_sha256>"
cards:
  - chunk_id: "<reviewed ID>"
    faithful: true
    location_correct: true
    no_leak: true
ocr_pages:
  - relpath: "example-scan.pdf"
    page: 24
    reference_characters: 250
    edit_distance: 5
```

The default `acceptance.review_mode: human_attestation` requires a human to
check and attest the review, including independent human transcriptions for
at least three reviewed physical pages per OCR book (or all pages if fewer).
Edit distance is measured against a reference transcription, not Vision
confidence.

When policy permits a separate agent to review the actual source pages and
locators instead, set `acceptance.review_mode: independent_agent_audit`.
Provide `reviewer_id`, `reviewer_model`, `evidence_manifest_path` and
`evidence_manifest_sha256` as well as the same reviewed-cards file and SHA.
The evidence manifest is a private JSON or YAML object:

```yaml
schema_version: 1
review_mode: independent_agent_audit
reviewer_id: "<independent reviewer identity>"
reviewer_model: "<reviewer model and version>"
alpha_content_sha256: "<same candidate content SHA>"
reviewed_cards_sha256: "<same review file SHA>"
```

The independent reviewer must check at least one searchable card per source
against its actual locator and independently transcribe at least three
physical pages per OCR source. Keep review evidence, sampling rationale and
reference transcriptions in restricted storage. The builder checks digests,
references and gate results; it cannot establish who inspected the sources
or infer whether the underlying evidence is genuine. The release manifest
records the selected mode and the verified evidence digest; agent audit
results are never entered under `human_review`.

For a `strict` release, both review modes require at least 90% faithful
reviewed cards, no bad source locations or leakage, at most 10% character
error on **every** sampled OCR
page, alpha Top-5 of at least 80%, and unchanged remediation regression and
isolation checks. Local rules may quarantine substantial text and can miss
mechanisms or misclassify negation; review and adjust only using the authorized
books, not market results. The optional `openai` annotation mode sends source
text to a separate OpenAI-compatible tagger; use it only where the source
permissions and endpoint explicitly permit that disclosure.

After all 40 books meet the intended coverage and the review is complete,
switch the plan to `release: strict` and use the publication index directories:

```sh
python scripts/ingest_books.py --config "$PRIVATE/rag-release.yaml" \
  --build-plan "$PRIVATE/build-plan.strict.yaml"
```

Strict publication requires both libraries, matched FAISS/BM25/record counts
and metadata, 384-dimensional certified model-compatible indexes, unique IDs,
per-source coverage, at least 19/21 remediation Top-1 and all 21 Top-3 with all
19 cards retrieved, and the alpha and review gates above. Failure leaves
the existing pointer unchanged; private parse/OCR caches remain usable. The
same-pair build lock prevents concurrent publishers. After a hard kill,
remove a stale `current-*.build-lock` only after checking that the writer is
gone and identifying its unpublished versions. Readers pin a UUID; planned
releases additionally bind the run to the manifest digest.

## Research-audited publication

Use `release: research_audited` only when the independent audit supports
research use but does not justify a strict release. It requires the full
40-source allowlist, each source's parse and searchable coverage gates, the
certified remediation archive, and the same staging retrieval, isolation and
context checks as `strict`. It requires `independent_agent_audit`, verified
review and evidence digests bound to the exact candidate content, at least one
reviewed searchable card per source, at least three sampled physical pages per
OCR source, and **zero leaks among reviewed cards**. Missing evidence or any
failed hard gate leaves the existing publication pointer unchanged.

Card faithfulness below 90%, source location errors, and individual OCR pages
above 10% CER do not block this tier. The manifest labels it
`release: research_audited`; under `independent_agent_audit` it records
`faithful_count`, `location_correct_count` and `no_leak_count` out of
`reviewed_cards`, plus `ocr_cer_passed`, `ocr_cer_total`, `ocr_cer_max` (null
if no OCR pages), and per-page CER. `strict_gate_met` is false when any of these
strict quality thresholds is missed, and `audit_caveats` lists the reasons.
These are sample results, not whole-library estimates. Treat cards as
discovery aids rather than factual evidence, and check original pages or EPUB
locators before relying on a claim, especially where OCR handles formulas,
figures or tables.

Build with the same publication config and a private reviewed plan:

```sh
python scripts/ingest_books.py --config "$PRIVATE/rag-release.yaml" \
  --build-plan "$PRIVATE/build-plan.research-audited.yaml"
```

Both published tiers advance one shared `current-*` pointer after both archives
and the manifest are complete. An experiment pins that UUID and verifies both
archival digests against the manifest; a `preview` is not a valid experiment
pin. Choosing the research tier does not change the `strict` gates.

## Online models and evidence

`configs/codex-oauth-astra-xhigh.yaml` selects Astra and `xhigh` for all four
online roles without changing the original Sol overlay. Make an experiment
overlay that includes it and **explicitly** sets the release library paths and
local query/rerank model settings. The ingest env configuration alone will not
configure a running experiment. This profile forces cards-only discovery with
bounded retrieval. The Critic does not receive source excerpts unless
`rag.retrieval.allow_critic_source_excerpts: true` is explicitly set after
checking permissions for the sources in the experiment. With permission,
evidence is still limited to two claims and a total excerpt budget. If no
source text may be sent, keep this off; source-grounded proposals will be
rejected, not verified against their own summaries.

Codex uses the dedicated BookAlpha OAuth profile, checks the account's
[model catalog](https://learn.chatgpt.com/docs/app-server#models) before an
explicit-effort request, and never automatically replays an in-flight timeout.
Verify model access with a synthetic no-tool turn before any experiment.
