# Score a web API model

`textprefbench run --backend api` sends each candidate pair to a Chat Completions endpoint: a provider's API, a
gateway, or a server of your own such as `vllm serve`. Evaluating and comparing the run works as for a
[local model](score-local.md#evaluate-and-compare).

```mermaid
flowchart TD
    cmd["run --backend api"] --> confirm{"prints the most requests<br/>and the endpoint:<br/>Send them?"}
    confirm -->|"n"| none["Nothing sent (exit 1)"]
    confirm -->|"y, or --yes"| send["--workers requests at once,<br/>within --max-rpm and --max-tpm"]
    send --> endpoint["endpoint"]
    endpoint -->|"reply"| scored["scored if it ended on its own"]
    endpoint -->|"rate limit, server or<br/>connection error"| resend["sent again after 2, 4, 8, ... 60 s"]
    resend --> endpoint
    resend -->|"12 calls failed"| later["left open; the others go on<br/>(exit 3 at the end: run it again)"]
    endpoint -->|"wrong key or model, no budget"| stop["stopped (exit 3): fix it, run it again"]
```

## Install and point at the endpoint

Install the [API extra](index.md#install).

```bash
pip install "textprefbench[api]"
```

Give the model as `openai/<name>` and the endpoint as `--base-url https://host/v1` (or `http://localhost:PORT/v1`
for a local server). The key is read from `$TEXTPREFBENCH_API_KEY` (if unset, the placeholder `EMPTY`, for a server
without a key), or from the variable that `--api-key-env NAME` names, which must then be set. OpenAI's and Azure's
own endpoints, other providers and the request settings: [API endpoints](models.md#api-endpoints).

## Example: a local server

Serve Qwen3-0.6B with vLLM in a second terminal (in an environment where vLLM is installed). `--reasoning-parser`
makes the server return the model's reasoning apart from its answer, since the api settings read the whole reply as
the answer:

```bash
export MY_KEY=...          # any secret; the server checks it
vllm serve Qwen/Qwen3-0.6B --port 8000 --served-model-name qwen3-0.6b \
    --reasoning-parser qwen3 --api-key "$MY_KEY"
```

In the first terminal, wait until the server answers (about a minute on one A100), then score:

```bash
export MY_KEY=...                       # the same secret
until curl -sf --noproxy '*' -H "Authorization: Bearer $MY_KEY" \
    http://localhost:8000/v1/models > /dev/null
do sleep 5; done
textprefbench run --backend api --model openai/qwen3-0.6b \
    --base-url http://localhost:8000/v1 --api-key-env MY_KEY \
    --dataset amazon_movies_tv --dataset goodreads_history_biography \
    --max-users 5 --out runs/qwen3-0.6b-api
```

The name after `openai/` is the server's `--served-model-name`. Before the first request, `run` prints the most
requests it may send and the endpoint, and asks `Send them? [y/N]`:

```
--backend api sends up to 2,500 requests for 500 open pairs (more if some fail and are sent again) to
http://localhost:8000; the endpoint may charge for each request
```

Without a terminal (a batch job), pass `--yes`. With the default 16 workers this server scored 9 to 10 pairs per
second on one A100. A stopped run resumes as a local one does.

The scores differ from a [local run](score-local.md) of the same model: the api settings send temperature 1.0 and
no token limit, while the vllm backend samples with the model's generation config (for Qwen3: temperature 0.6, top_p
0.95, top_k 20) and at most 16,384 tokens. `vllm serve` takes top_p and top_k from that config but the temperature
from the request: add `--set request.temperature=0.6 --set request.max_completion_tokens=16384` to sample as the
local run does.

## Spend and rate

| Option | Default | Does |
|---|---|---|
| `--max-requests N` | none | stops after N calls, those of failed requests included (exit 3); a rerun continues |
| `--workers N` | 16 | requests at once |
| `--max-rpm N`, `--max-tpm N` | 500, 2,000,000 | requests and prompt tokens per minute |
| `--timeout S` | 600 | seconds one request may take |
| `--attempts N` | 5 | requests per pair until one gives a score; a [failed call](#when-calls-fail) uses none; must stay the same for a run folder |

The limits may change between sessions of a run; `--base-url` may not. The api settings send temperature 1.0 and
no seed or token limit: add `--set request.seed=N` or `--set request.max_completion_tokens=N`, and
`--set retry_request.<field>=...` for the attempts after the first ([settings](models.md#settings)).

## When calls fail

A run survives a busy or restarting endpoint. The printed messages quote the endpoint's own.

| What happens | What `run` does |
|---|---|
| rate limit (429), server error (5xx), timeout or lost connection | sends the request again after 2, 4, 8, ... 60 seconds, or later if the endpoint asks (`Retry-After`); after 12 failed calls (about 7 minutes of waits) it leaves the pair open and goes on |
| 5 requests fail with no reply in between | pauses all sending for such waits, until the endpoint answers; after 30 minutes the run stops (exit 3), as it does when the endpoint asks for a longer wait |
| wrong key (401), no access (403), unknown model or URL (404), budget used up | stops at once (exit 3) |
| the endpoint refuses one prompt (another 4xx, such as a prompt that is too long) | uses one attempt of the pair |
| the endpoint refuses 20 requests in a row | stops: the model or a request setting is wrong; no attempt is used |

Pairs left open have no row in the run folder: the command ends with their number and the reasons (exit 3), and
running it again asks only them.

| Message | Fix |
|---|---|
| `HTTP 401: ...`, `HTTP 404: ...` | check the key variable, `--model` and `--base-url` |
| `no request was answered in 30 minutes (...)` | check that the endpoint runs, or lower `--max-rpm` or `--workers` |
| `the variable that --api-key-env names is not set` | export the key in that variable, or leave `--api-key-env` out for a server without a key |
| `--base-url: use HTTPS, or HTTP on a local server` | an `https://` address, or `http://localhost` |
| `--api-key-env applies with --base-url` | without `--base-url` the provider's own variable holds the key (`OPENAI_API_KEY`) |
| another provider than `openai/` or `azure/` | its OpenAI-compatible endpoint: `--model openai/<model> --base-url URL` |
