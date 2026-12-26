# Local service operations and exposure boundary

The corpus is public Anthropic documentation. This is not a private-document,
multi-tenant or banking-compliant service. The repository ships a React 19 SPA
and a hardened single-host container stack (`Dockerfile` + `compose.yaml`) for
local `$0` reproduction; public cloud hosting (e.g. Azure) is intentionally out
of scope unless an operator provisions TLS, secret management, and compute.

## Configuration

The default runtime uses `RAG_ANSWER_POLICY=portable` with local open-weight CPU embeddings (`microsoft/harrier-oss-v1-0.6b` + `BAAI/bge-reranker-v2-m3`) and an OpenAI-compatible LLM provider (`CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN`, `GEMINI_API_KEY`, or a local `Ollama` endpoint via `RAG_LLM_BASE_URL`), plus `DATABASE_URL`. Credential files are never generated or read by validation scripts.

When using `RAG_ANSWER_POLICY=attributed` or `grounded`, default provider URLs target the official HTTPS `https://api.anthropic.com` and `https://api.openai.com/v1` endpoints (`ANTHROPIC_API_KEY` and `OPENAI_API_KEY`). Non-loopback provider URLs strictly require HTTPS, and no provider keys are passed into model prompts or returned in HTTP error payloads.

`uv sync --frozen` installs the serving runtime; `uv sync --frozen --all-extras` installs evaluation (`ragas`, `datasets`, `langchain-openai`) and development (`pytest`) packages.

Pinned bundles are selected via the active channel (`scripts.manage_bundles`) or `RAG_BUNDLE_ID`. In `RAG_ENV=service`, arbitrary per-request bundle overrides are rejected and `RAG_API_TOKEN` (>= 32 chars) is required. Setting `RAG_BUNDLE_ID` in `service` mode acts as explicit operator deployment approval (sealed graphs carry immutable `quality_approved=False` under database triggers).

## Request execution

- Async HTTP handlers dispatch synchronous agent work to a bounded executor.
- One admitted query per process by default; configurable up to four.
- Default provider timeout 45 seconds, total request deadline 180 seconds,
  request public-rate budget $2, process minute budget $5, and 20 requests/minute.
- Model/embedding SDK retries are disabled; graph retries use explicit versioned
  jobs. Unknown failed-call usage retains its conservative reservation.
- Context projection removes whole prior turns rather than splitting tool pairs;
  an oversized current turn fails explicitly. Search context is bounded.
- Reranking is serialized for shared-model safety. Embeddings are reused only
  within one request; reranker scores also reuse identical query/candidate inputs.
  No permission-sensitive cross-request answer cache is added.
- Database/client reuse avoids per-step construction. Database connections have
  acquisition/connect/statement timeouts, rollback behavior and session-lock resets.

Deadline/disconnect cancellation is **cooperative**. An in-flight synchronous SDK
call or local reranker cannot be forcibly killed. The admission slot stays held
until the worker actually exits, preventing timeout-driven concurrency leaks.
Shutdown marks work cancelled and stops accepting executor work; the deployment
must allow draining through the provider timeout. Native async internals, forced
process isolation and multi-process admission are not claimed.

## HTTP interfaces

- `/health`: process liveness, no provider/database credentials needed.
- `/ready`: configuration/database/index checks; model connectivity is not probed.
- `/query`: validated answer, sources, version/path provenance, runtime/cost metadata.
- `/query/stream`: provisional SSE tokens followed by explicit completed/incomplete
  status or error. Provisional text is not a finished verified answer.
- `/metrics`: bounded process-local stage p50/p95/p99 and estimated usage/failures.

HTTP output is JSON/plain-text content, never model-generated HTML. The React
SPA renders prose via `react-markdown` without raw HTML plugins, blocks `<img>`
tags, enforces `https?://` link schemes, and opens external citation links with
`target="_blank" rel="noopener noreferrer"`.
Citation links are rendered from retrieved IDs/metadata. Unique retrieved path
hints can be canonicalized; unknown paths are rejected and secondary references
are not treated as retrieved sources. This does not prove sentence-level entailment.

## Exposure safeguards

Keep local development bound to `127.0.0.1`. Without `RAG_API_TOKEN`, non-loopback
clients are rejected. `RAG_ENV=service` requires a token of at least 32 characters,
explicit `RAG_ALLOWED_HOSTS`, TLS at the deployment boundary, and an approved index.
The token authorizes public-corpus queries only; no administrative actions are exposed.
Use a secret manager and configure trusted reverse proxies during deployment.

Bodies are bounded even when chunked; compressed bodies and non-JSON query inputs
are rejected. CORS origins must be explicit. Trusted-host checks and no-store/
nosniff headers apply. Rate and cost limits are process-local, not a distributed
quota or an identity-provider integration.

Trace content/callback capture is disabled by default. `RAG_TRACE_CONTENT=1` is an
explicit public/synthetic-data debugging choice; it is not an automatic PII scrubber.
Manual spans retain operational metadata without question/answer/source contents.
Raw exception text is not returned or logged by query/tool boundaries. Retention,
private-data revocation/purge and end-user ACLs require separate design before any
restricted corpus is introduced.

## Validation and remaining deployment work

`scripts.validate_local` runs provider-free development assertions, with optional
`--database` baseline parity checks. The formal provider-free `pytest` unit suite
lives under `tests/`. The GitHub Actions CI workflow (`.github/workflows/validate.yml`)
builds the React SPA (`npm ci && npm run build`), runs `pytest`, `scripts.validate_local`,
`scripts.security_audit --history`, and `uv lock --check` with no paid model calls.

Source/history scans intentionally exclude denied credential-file contents and
report their scope. Dependency audits distinguish runtime from evaluation extras.
Evaluation cache directories must be trusted; do not open externally supplied
pickle/DiskCache files. Package vulnerability results are not service exploitability
proofs or a blanket security certification.

Additional gates required only if exposing publicly in the cloud (`RAG_ENV=service`):
`amd64` multi-arch image build if deploying off Apple Silicon, container image
vulnerability scan, TLS termination + secret manager, trusted reverse-proxy
configuration, cloud budget alerts, draining/readiness verification, and
deployment smoke validation. No cloud resources have been provisioned.
