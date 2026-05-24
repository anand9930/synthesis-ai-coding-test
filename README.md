synthesis ai engineer coding test

name: anand
email: anandanand9930@gmail.com
python: 3.12
total time: ~4 hours


ai tool disclosure

test cases were generated with ai but derived from my manual implementation.

install + run

uses uv for deps and env.

```bash
# 1. install deps (creates .venv/ and resolves uv.lock)
uv sync

# 2. env vars
cp .env.example .env
# edit .env and set HF_TOKEN to a real hugging face token (this is needed to be set regardless for you use mock llm or an real llm as it would download the embedding model in q4)

# 3. tests (q1, q2, q3)
uv run pytest

# 4. q3 demo
uv run python -m q3_vector_store.demo

# 5. q4 rag pipeline (default = MockLLM, deterministic. indexes once, persists, reuses)
# first run downloads sentence-transformers/all-MiniLM-L6-v2 to ~/.cache/huggingface/ (~80 MB).
uv run python -m q4_rag_pipeline.rag_pipeline
uv run python -m q4_rag_pipeline.eval

# 5b. q4 with the real HF LLM (opt-in. HF errors propagate, no mock fallback)
Q4_USE_REAL_LLM=1 uv run python -m q4_rag_pipeline.rag_pipeline

# 6. q5 extraction (always real HF, prompt engineering is the point)
uv run python -m q5_prompt_engineering.run_extraction
```


repo layout

```
synthesis/
├── config.py                  # pydantic-settings, single source of truth
├── logger.py                  # shared stderr logger (INFO / WARNING / ERROR)
├── q1_decorators/             # @timed, @retry, @cache_with_ttl
├── q2_metaclass/              # AutoRegister + Plugin registry
├── q3_vector_store/           # numpy-only cosine VectorStore
├── q4_rag_pipeline/           # HF async rag over openapi + service metadata
└── q5_prompt_engineering/     # HF async transcript extraction
```


q1 decorators

stdlib only.

@timed
time.perf_counter. log to stderr via shared logger. try/finally so it still records on exception. functools.wraps preserves signature / name / doc.

@retry
max_attempts is total tries (1 initial + N-1 retries). sleep backoff * 2**(n-1) before retry n. re-raise the last exception. only retry on listed exceptions, let others propagate.

@cache_with_ttl
plain dict {key: (value, expires_at)} guarded by threading.Lock. hit -> del + reinsert. evict -> del cache[next(iter(cache))]. purge expired before evicting. lock released while the wrapped function runs. key = (args, tuple(sorted(kwargs.items()))). unhashable args -> TypeError straight from the dict lookup, no manual hash() check.

stack on fetch_user
cache outermost, retry middle, @timed innermost.
so: timing and retry only fire on cache misses. @timed measures the real call, not the cache hit.


time: ~45 min
refs: [functools.wraps](https://docs.python.org/3/library/functools.html#functools.wraps)
improve: add pytest-cov thresholds in pyproject.toml once coverage on q1-q3 is established.


q2 metaclass

stdlib only.

AutoRegister(type).__new__ builds the class via super().__new__, short-circuits on Plugin itself, then reads kind and version straight from the class namespace to confirm they are plain class attrs (not just annotations). missing or wrong type -> TypeError at class creation. duplicate kind -> ValueError at class creation.

from_dict classmethod injected via inspect.signature(cls.__init__). unknown keys raised as a sorted list in the ValueError message.

Plugin.registry: dict lives on the base class, keyed by kind. base Plugin itself is not registered.


time: ~30 min
refs: [python data model (metaclasses)](https://docs.python.org/3/reference/datamodel.html#metaclasses), [inspect.signature](https://docs.python.org/3/library/inspect.html#inspect.signature)
improve: from_dict field aliasing. auto-discover subclasses across modules via an importable registry helper.


q3 vector store

numpy only. internal storage is dict[str, ndarray] for vectors + dict[str, dict] for metadata. vectors get stacked into a matrix lazily inside search. mutations (add / delete / re-add) stay O(1) and never touch a matrix.

storage choice
two options for holding the vectors.
1. one np.ndarray of shape (n, dim) with a parallel id->row map. every add / delete / update rebuilds the matrix -> O(n).
2. {id: ndarray} dict. no row numbers, no id->row map. stack into a matrix at search time, O(n) once per search. add / delete / update are dict ops, O(1).
pick: 2. spec needs cheap delete and in-place update, dict wins.

add idempotency
re-adding the same id overwrites the vector and metadata in place. self.vectors[id] = vector; self.meta[id] = metadata or {}. dict assignment is idempotent, no row bookkeeping. if metadata is None on re-add, meta is wiped to {}, on purpose. add is full replace, not merge.

search math
cosine. mask = (mn>0) & (qn>0) so 0/0 doesnt blow up. masked rows keep score 0.0. sort desc, tie-break by id, top k.

filter
AND of exact-match key/value on metadata. missing key -> dict.get returns None -> id skipped.

save / load
one pickle blob of {dim, vectors, metadata}. json was the alternative but numpy arrays dont go into json without extra encoding. pickle isnt safe for untrusted files, fine here since the index is local-only.

small choices
float32 not float64 (half the memory, sentence-transformers gives float32 anyway). tie-break by id, not insertion order (deterministic after save+load).

tests
empty index, k > size, dim mismatch on add + search, zero query, zero stored vector, re-add updates in place, filter AND match, delete returns existed, add_batch, save/load round-trip on disk, SearchResult shape.

time: ~45 min
refs: [numpy.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html)
improve: swap dict-of-vectors to a contiguous matrix with a free-list once size exceeds ~10k. wire the LSH bonus (approx_search) into the q3 store and benchmark recall@5 against exact search.


q4 rag pipeline

small RAG over two files. openapi.json is the API spec; live_service_metadata.json carries rate_limit_rpm / base_url / tenant per path. goal: answer a question by pulling the right endpoint and writing a 1 to 3 sentence answer that cites endpoint + params.

loaders
document_loader.py parses openapi 3.1 into per-(method, path) records. metadata json keyed by path. build_chunks joins each endpoint's spec block with its metadata entry into one self-contained chunk.

chunking
1. one chunk per file -> too coarse.
2. per section, split spec and metadata into separate chunks -> fragile. a joined query like "what is the rate limit for billing" needs both in top-k. miss either and the answer is half.
3. per endpoint joined, spec + metadata for the same path stitched into one text block -> one hit answers spec, metadata, or both.

what goes inside each joined chunk:
spec side: method, path, summary, parameters (name, type, required/optional), auth, responses.
metadata side: rate_limit_rpm, base_url, tenant.
path is the join key.

chunk id: f"{METHOD}_{path}", e.g. POST_/billing/create. stable and readable.

pick: 3. no overlap, no token-count splitting, each endpoint is small enough on its own.

metadata vs text
each chunk carries two things. text gets embedded and goes into the LLM context. metadata (summary, method, path, param_names, rate_limit_rpm, base_url) is what MockLLM reads directly, no re-parsing.

embeddings
sentence-transformers/all-MiniLM-L6-v2, 384-d, local. no HF call for embedding. HF_TOKEN only needed for chat. lazy load on first .embed(). reloading a persisted index never touches the embed model.

pick: local sentence-transformers, lazy load.

vector store
reuse q3. q4_rag_pipeline/vector_store.py just re-exports.

index persistence
path: settings.index_path, default q4_rag_pipeline/.index (gitignored). first run -> embed, save. next run -> load, skip embedding.

pick: load if exists, else embed + save.

mock vs real LLM
default = MockLLM. same output every time. reads summary / method / path / param_names / rate_limit_rpm / base_url from the top chunk and stitches the spec sentence. no network, no creds.
opt-in = HFLLM. flip Q4_USE_REAL_LLM=1. HF Inference Providers, provider=auto, model meta-llama/Llama-3.1-8B-Instruct. errors come out raw, no wrapping.
both have the same async generate(query, chunks). RAGPipeline doesnt know which one its holding.

pick: MockLLM default, HFLLM opt-in. selection in main(), pipeline is settings-unaware.

retrieve -> generate
embed query. search top-k (default 5). pass SearchResult list to llm.generate. ask for 1 to 3 sentences citing endpoint + params.
query() called before index() -> log warning, return ("", []). soft contract per CLAUDE.md §10.

eval
3 queries, 3 retrieval modes.
spec only: "how do I list customers" -> GET /customers.
metadata only: "what is the rate limit for the billing endpoint" -> joining proves itself.
joined: "how do I create a billing record, and what is the rate limit" -> one chunk has both.
manual judgment: spec=correct, metadata=correct, joined=partial. MockLLM stitches both halves as templated prose, not a real synthesis. honest reading.

time: ~60 min
refs: HF Inference Providers chat completion, huggingface_hub InferenceClient guide, openapi 3.1 spec
improve: add hybrid (BM25 + vector + RRF) retrieval and report per-query-type lift. replace MockLLM with a small retrieval-grounded extractive generator that reads top-k chunks and selects literal spans, not a template stitch. add unit tests covering the chunk builder and the index-cache-hit path with a stubbed HF client. stamp the embedding dim into the .index filename so old indexes auto-evict if the embed model ever changes.


q5 prompt engineering

task: bank support transcript -> 5 fields (name, country, amount, payment_mode, date), one comma-separated line.

prompt-engineering task. no regex. the LLM does the work. q5 always hits the real HF LLM, mocking would defeat the point.

prompt shape
system + user. one shot, no chat history. system has the role and all the rules. user template just has {transcript}. why split: rules dont belong in the user turn, user turn is just the data; keeping rules in system also helps providers cache it. few-shot examples sit inside prompts.md so a human can read them, not sent as few-shot turns. saves tokens.

pick: system + user. examples in prompts.md but not few-shot.

field rules
name: strip commas inside the name. "Smith, Jr." -> "Smith Jr.". else the CSV breaks.
country: as-is.
amount: numeric only. drop currency symbols, currency words (USD, pesos, dollars), thousands separators. keep decimals. "$1,250.50" -> "1250.50".
payment_mode: one of CREDIT_CARD, DEBIT_CARD, BANK_TRANSFER. credit card -> CREDIT_CARD. debit card -> DEBIT_CARD. wire / transfer / bank -> BANK_TRANSFER.
date: YYYY-MM-DD. if year not stated, assume 2024. vague stuff like "the other day", "mid-year" -> MISSING.
missing or unsure anywhere -> the literal word MISSING. not empty, not null.

output rule
one comma-separated line. no quotes, no markdown, no extra words. system prompt says so. run_extraction.py also picks the first non-empty line and strips backticks in case the model wraps it in a code fence.

async fan-out
extract() is async (network call). main() reads all .txt files and runs them through asyncio.gather. N transcripts cost ~1 round-trip not N. only the network step is async.

pick: asyncio.gather, not sequential.

failure modes seen
1. model occasionally wraps output in backticks or labels it "Output:". mitigated by stripping backticks and taking the first non-empty line.
2. for "Smith, Jr.", smaller models sometimes keep the comma. the explicit rule in the system message helps.
3. ambiguous dates ("last Tuesday", "mid-year") sometimes get filled in. the vague-date rule reduces this.

examples shipped (3 .txt under examples/)
01_easy.txt: Priya Sharma, India, $1,250.50, debit card, 2024-03-15.
02_partial.txt: Carlos Mendes, Brazil, 500, bank transfer, MISSING date.
03_adversarial.txt: Smith, Jr. (comma in name), Germany, USD 2,300.75 (currency word + thousands + decimals), credit card, "last Tuesday" -> MISSING.

time: ~30 min
refs: same as q4 (HF docs)
improve: self-check second pass that re-validates the output line against a regex and re-prompts on mismatch. expand few-shots to cover each adversarial axis (comma in name, currency word, vague date) one example each.
