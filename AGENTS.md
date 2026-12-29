# img contributor instructions

img is a local, non-destructive Linux Qt desktop application. Read PLAN.md before extending it.

## Architecture
- `src/focal/core`: filesystem scanning, metadata, XDG paths and Qt job adapters.
- `src/focal/database`: SQLAlchemy entities, paginated queries and embedded Alembic migrations.
- `src/focal/ai`: optional local face/OpenCLIP providers, fingerprinted inference, vector indexes and identity corrections.
- `src/focal/services`: authoritative tags, library organization, duplicate grouping, map queries and backup/restore.
- `src/focal/core/search.py`: structured metadata filters, independent of semantic scores.
- `src/focal/ui`: Qt widgets and models. Inject services; keep inference out of widgets.
- Originals are read-only. Catalog favorites do not modify EXIF.
- Heavy decoding, hashing, thumbnail reads and queries run in QThreadPool workers.
- SQLite uses WAL, short transactions, one session per operation; never share sessions across threads.
- Persist thumbnails outside SQLite. Bound decoded thumbnail cache and metadata pages (eight pages of 200 rows).
- Viewer navigation queries the filtered catalog independently of cached grid pages.
- Scanner progress includes unchanged/error files; discovery uses a temporary SQLite table.

## Commands
```
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pidx
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q
.venv/bin/ruff check src tests packaging
.venv/bin/black --check src tests packaging
.venv/bin/mypy src/focal tests packaging
.venv/bin/python packaging/check_conventions.py
.venv/bin/python -m pip check
.venv/bin/actionlint
```

Format Python with `.venv/bin/black src tests packaging`. Ruff checks imports, lint, docstrings,
annotations, bug patterns, Python upgrades, and selected unsafe execution patterns. Use actionlint
to validate GitHub Actions workflows and `pip check` to verify installed dependency compatibility.

### Mutation testing and branch coverage

```
.venv/bin/pip install -e '.[dev,mutation]'
(
  pidx_check_xdg=$(mktemp -d)
  export XDG_CONFIG_HOME="$pidx_check_xdg/config" XDG_DATA_HOME="$pidx_check_xdg/data"
  export XDG_CACHE_HOME="$pidx_check_xdg/cache" QT_QPA_PLATFORM=offscreen
  .venv/bin/mutmut run --max-children 2
  .venv/bin/coverage run --branch --source=focal -m pytest -q
)
.venv/bin/mutmut results
.venv/bin/coverage report -m
```

The configured mutation run covers metadata extraction and structured search validation with
synthetic tests. Run it for changes to those paths and review surviving mutants for meaningful
test gaps with `mutmut show` and a mutant ID. Extend `only_mutate` and the pytest selection in
`pyproject.toml` when analyzing other code. Use isolated XDG storage for local mutation and coverage
runs. CI runs the scoped mutation job on manual dispatch and reports the results for review.
Keep generated `mutants/` and coverage files out of commits.

Use Python 3.12+. Add migrations when schema changes.
Test meaningful changes with synthetic data; tests must not require models or downloads.
Never claim a check passed unless executed. Do not add empty callbacks or pretend AI works.
Disabled features must be labeled and PLAN.md kept accurate. No telemetry, uploads, network
listeners, model downloads or photo deletion without explicit user initiation. Future face
providers must document weight licenses and preserve user corrections across reprocessing.

## Code readability

- Use names that describe the domain and distinguish states that matter. Prefer `photo_id`,
  `catalog_revision`, and `minimum_face_count` over generic names like `value` or `result` when
  the meaning would otherwise be unclear. Include units in names when they affect how a value is used.
- Keep the main path in execution order. Use guard clauses for invalid inputs and early exits when
  they reduce nesting. Name intermediate results when they explain a condition or transformation.
  Make the order of validation, writes, and publication easy to follow.
- Keep related work together and use the existing widget, worker, service, and database boundaries.
  Reuse the implementation that owns a shared rule. Extract a helper when naming the operation makes
  the caller easier to read or when it removes genuine duplication. Keep short, single-use logic inline
  when a helper would force the reader to jump between definitions to follow the operation.
- Make side effects clear at the call site. When a change crosses a thread, transaction, or filesystem
  boundary, make it easy to see where work runs, when state becomes visible, and what cancellation or
  failure leaves behind. Explain constraints and decisions in comments where the code cannot convey them.
- Keep readability changes close to the behavior being changed. Before finishing, read the diff from
  the feature's entry point through its result and check that names, branches, and side effects tell a
  consistent story. Check that existing callers and stored data still work as expected.

## Face recognition invariants

Never use model-name initializers that download weights. Load explicit local ONNX files, disable
ONNX Runtime telemetry and record model licenses. Face inference/edit operations share one serialized
worker. Store embeddings/crops outside SQLite under private data storage. Do not compare incompatible
model fingerprints or transfer identities blindly across changed photo checksums. Preserve locked
assignments, ignores and negative matches during regrouping; new auto assignments remain suggestions.
Tests must use injected providers or locally generated ONNX constants, never downloaded real weights.
See docs/FACES.md for workflow and limitations.

## Preset downloads

Users may explicitly download a preset after acknowledging its weight license in Face settings.
Only `ai/model_catalog.py` performs these downloads; do not add startup/inference network requests.
Keep release sizes/digests pinned, use HTTPS, validate archives and stage installations before activation.
Tests must inject synthetic archive responses and never fetch pretrained weights. Preserve the custom
ONNX option and offline use. Model switching must continue to preserve archived identity corrections.

Minimum faces per person defaults to 3. Derive small-group suppression from current, non-manually-ignored
face support; do not permanently ignore them or exclude them from future clustering candidates. Preserve
named/confirmed user identities and manual ignores. Use the shared supported-people query consistently
for People, photo filters and face overlays, and retain an explicit review path for hidden groups.

## Semantic search invariants

Use paired image/text encoders from the same architecture/checkpoint fingerprint; normalize both.
Native local OpenCLIP safetensors only; disable implicit image/text weight downloads and keep BPE local.
Only the explicit model-catalog downloader may access checkpoint hosts after user acknowledgement.
Embeddings and index generations live outside SQLite; preserve source/model versions, verify snapshot
checksums and publish a completed generation atomically. Rebuild from authoritative current embeddings.
Use SQL metadata filters independently of relevance; scores are estimates, not probabilities or facts.
Unreviewed suggestions are not accepted tags. Preserve manual tags and accepted/rejected decisions when
changing models, vocabulary or thresholds. Tests use fake providers, synthetic archives and generated
small OpenCLIP weights, never real pretrained downloads. Keep FAISS optional with a correct fallback.

## Library and restore invariants

Catalog Trash never deletes originals or clears ratings, tags, memberships or biometric corrections.
Normal browsing, People, semantic search and map queries exclude trashed/missing photos; Trash includes
missing records for review. Preserve IDs only for unambiguous checksum-matched moves within one root.
Similarity generations publish atomically; cancelled work retains prior groups and reusable hashes.
Maps use bundled Natural Earth geometry; never add implicit tile/geocoding requests. Watch discovery
is bounded and backed by periodic reconciliation. Disk-cache eviction requires a managed marker and
never removes catalog originals, face crops, embeddings or weights.

Persist only local jobs; never automatically resume model downloads. Keep explicit cancellations
terminal and graceful-shutdown interruptions resumable. Apply restored databases only before Store
opens, under the catalog process lock. Verify archive entries/assets and SQLite before staging restore;
keep a safety snapshot and old assets. Backups omit originals and rebuildable caches and use private
permissions. Tests must cover restore/migration and preservation using generated data only.

## Release invariants

`packaging/release.py` builds local artifacts; publishing is separate and never automatic. AppImage
builds require explicit local appimagetool/runtime paths; never fetch a runtime implicitly or bundle
model weights. Base bundles omit optional AI libraries and must say so; do not claim AI bundle, Flatpak,
CI, FUSE or cross-distribution success without running those checks. Preserve Python/third-party notices.
Frozen AppImage restarts and desktop installation use the persistent APPIMAGE path, not its temporary
mount. `--smoke-test` must isolate XDG paths and leave the user's library untouched. Keep keyboard
navigation and accessible location selection usable. Benchmark synthetic catalog data separately from
real image decoding/inference; document native-memory and host-compatibility limits.

## Documentation, typing, and test structure

These requirements apply to every maintained Python file in `src/`, `tests/`, and `packaging/`,
including private functions, nested callbacks, test fixtures, test doubles, and build scripts.
Update docstrings and annotations when behavior or signatures change.

- Every module, package, class, function, method, constructor, and named callback must have a
  meaningful docstring. Describe its purpose and observable behavior; document non-obvious return
  values, units, side effects, errors, privacy boundaries, and invariants where relevant. Do not use
  placeholder prose or merely repeat the definition name. Lambdas should remain short and obvious;
  use a documented named callback for substantial behavior.
- Annotate every parameter (including variadic arguments) and return value. `self` and `cls` need
  no redundant annotation. Use concrete Qt event/payload types, service models, typed fixture tuples,
  protocols, generics and callable signatures. Use `-> None` for procedures and `NoReturn` for
  callbacks that always raise. Keep optional values explicit and narrow them before use.
- Reserve `Any` for genuinely dynamic external interfaces or heterogeneous metadata, not as a
  shortcut around a known contract. Do not suppress type errors or weaken checks to make validation
  pass. Negative tests may use an explained `cast` to preserve deliberately invalid runtime inputs.
- Every test follows Arrange–Act–Assert with explicit `# Arrange`, `# Act`, and `# Assert` sections.
  Arrange fixtures and prerequisites, execute the behavior in Act, then verify results and invariants
  in Assert. Capture state-changing call results before asserting; do not hide actions inside assertions.
- Workflow/integration tests may repeat clearly separated AAA cycles when later steps depend on
  earlier state. Exception tests may use `# Act / Assert` with `pytest.raises`. Put worker/widget
  teardown under `# Cleanup`. Do not relabel setup or empty comments as an action. Prefer splitting
  independent scenarios or parameterizing them rather than accumulating unrelated behavior.
- Run Ruff documentation/annotation checks, Black, mypy across all three directories, and
  `packaging/check_conventions.py` (which includes private/nested definitions and AAA coverage),
  followed by the relevant tests. Keep these checks enabled in CI.

## Application identity

The user-facing name and primary command are `pidx`; the distribution is `pidx-photos` and desktop ID
is `io.github.pidx.img`. Keep the internal `focal` Python package, XDG `focal` directories,
QSettings keys, existing cache sentinel, model fingerprints and catalog schema identities compatible.
Do not reset or relocate a user's catalog, presets or corrections as part of branding changes.
The `focal` console command remains a backwards-compatible alias. New UI, launchers, artifacts and
documentation must use `pidx`; original copyright notices and persisted format identifiers stay intact.


# Development principles

- Never modify original photographs.
- Use synthetic or approved test images during development.
- Never upload personal photos to external APIs without consent.
- Design for libraries containing 100,000+ photographs.
- Avoid loading full-resolution images into gallery views.
- Use background workers for expensive image processing.
- Make indexing resumable and idempotent.
- Version embeddings and ML models.
- Benchmark ML changes against a fixed evaluation dataset.
- Preserve EXIF metadata and colour profiles.
- Test database migrations against existing libraries.
- Run relevant tests after making changes.
