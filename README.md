# Trial Scout

Private clinical-trial matching on your own PC: a local Chroma DB of 48,714 ClinicalTrials.gov trials, plugged into the Yankee AI desktop agent as a Knowledge library and an MCP connector. The patient note never leaves the machine.

**Result.** On 50 held-out TREC Clinical Trials 2022 patients, the pipeline (picked on the 2021 patients only) reaches **nDCG@10 0.608**, against 0.192 for Yankee AI's default retrieval settings (Multilingual MiniLM, 1,000-character recursive chunks) and 0.297 for BM25. Paired bootstrap difference vs. the Yankee default: +0.416 (95% CI +0.339 to +0.487). Every number here comes from [results/numbers.json](results/numbers.json).

Video (Part 1: vector DB, Part 2: Yankee AI demo): https://youtu.be/Iqq9A0h6TkA
Vector DB and data: https://www.kaggle.com/datasets/toukoursin/trial-scout-chroma-db-of-48714-clinical-trials
Kaggle writeup: https://www.kaggle.com/competitions/privacy-first-agentic-ai/writeups/trial-scout-private-clinical-trial-matching-with

## How it works

![Architecture](docs/fig_architecture.png)

```
Yankee AI (Windows, local GGUF model)
   │  POST http://127.0.0.1:8765/search {"query": <patient note>, "top_k": 5}      (Knowledge library)
   │  POST http://127.0.0.1:8765/mcp  search_trials / get_trial / check_exclusions (MCP connector, Remote Endpoint)
   ▼
trial_scout_server.py  (FastAPI, 127.0.0.1 only, logs timings, never the note)
   1. age + sex parsed from the note (regex, local)
   2. query embedding (BAAI/bge-base-en-v1.5, CPU)
   3. Chroma DB  trials_M16: top 1000 field chunks (HNSW, cosine)
      trial score = best profile or inclusion chunk (exclusion criteria kept out of the match score)
   4. BM25 over full trial text, fused by reciprocal rank (k = 100)
   5. trials whose age/sex limits exclude the patient moved down
   6. MedCPT cross-encoder re-ranks the top 50 (benchmark; the laptop server uses --rerank-depth 20)
   ▼
up to 3 trials (--max-results; Yankee AI asks for 5) with NCT id, status, age/sex fit,
matching passage, exclusion to check, registry link

Yankee AI → Ollama provider → server/ollama_shim.py :11434 → llama-server :8081 (same Gemma GGUF, 8,192 context)
```

Key idea: **eligibility-aware chunking.** Each chunk holds one field of the trial (profile, inclusion or exclusion) with a context header, instead of 1,000-character windows that mix inclusion and exclusion criteria. Exclusion criteria stay out of the match score and are shown to the clinician as the criterion to check (a penalty for matching exclusions was tried and made results worse). Full method and results: [docs/writeup.md](docs/writeup.md).

## Results (nDCG@10; tune = TREC 2021, held out = TREC 2022)

| configuration | nDCG@10 2021 (tune) | nDCG@10 2022 (held out) | P@10 2022 | R@100 2022 |
|---|---|---|---|---|
| Yankee default (MiniLM, recursive) | 0.194 | 0.192 | 0.154 | 0.124 |
| best dense (bge_base+field) | 0.408 | 0.492 | 0.414 | 0.335 |
| hybrid | 0.454 | 0.505 | 0.406 | 0.317 |
| hybrid+filter | 0.476 | 0.539 | 0.448 | 0.310 |
| hybrid+filter+rerank10 | 0.493 | 0.539 | 0.448 | 0.310 |
| hybrid+filter+rerank20 | 0.515 | 0.579 | 0.484 | 0.310 |
| **hybrid+filter+rerank50** (final) | 0.532 | 0.608 | 0.528 | 0.310 |

All configurations: [docs/writeup.md](docs/writeup.md), run files in `results/runs/`.

On a 2017 laptop (Intel i7-7820HQ, 4 cores, 16 GB RAM, CPU only, re-ranking the top 20) the running server, called over HTTP like Yankee AI calls it: nDCG@10 0.576 on the 2022 patients, median 14,051 ms per query.

## Reproduce

1. **Data + benchmark (Kaggle, free T4).** Run `kaggle/prep/prep.py` (downloads TREC CT 2021/2022 topics and qrels, the ClinicalTrials.gov 2021-04-27 snapshot) then `kaggle/bench/bench.py`. The second writes `numbers.json`, `runs/`, `chroma_db.zip`, `bm25_index/`, `golden_set.jsonl`. Public notebooks: `toukoursin/trial-scout-prep`, `toukoursin/trial-scout-bench`.
2. **Local server (Windows or Linux, Python 3.12).**
   ```
   pip install -r server/requirements.txt
   # DATA = the Kaggle dataset: chroma_db/, bm25_index/, trials.jsonl, pipeline.json
   python server/trial_scout_server.py --data DATA --rerank-depth 20   # http://127.0.0.1:8765 (CPU)
   python tools/eval_server.py --data DATA                  # laptop nDCG + latency
   ```
3. **Yankee AI 1.0.4.** Bookshelf icon → Manage libraries → add `http://127.0.0.1:8765`. Tools → Settings → Connectors → Custom → Remote Endpoint: `http://127.0.0.1:8765/mcp` (the app reports 3 tools). The Local CLI (stdio) route with command `python` starts the app's own bundled executable in 1.0.4, so use the HTTP endpoint; `server/trial_scout_mcp.py` is the stdio version for other MCP clients.
4. **Model.** We used `unsloth/gemma-4-E2B-it-GGUF` Q4_K_M. Yankee AI's built-in runtime crashed on prompts over about 2,100 tokens on our laptop, so we run the same file in llama.cpp:
   ```
   llama-server -m gemma-4-E2B-it-Q4_K_M.gguf -c 8192 --port 8081 --jinja
   python server/ollama_shim.py        # Ollama API on 127.0.0.1:11434 → llama-server
   ```
   Then Settings → Models & Retrieval → Ollama → Refresh Models → `gemma-4-e2b-it (llama.cpp)`.
5. **Docs.** `tools/summarize.py` builds `results/numbers.json`; `tools/render_docs.py` fills README and writeup from it; `tools/figures.py` draws the figures.

## What is real and what is not

* Real: the 48,714 trial records (ClinicalTrials.gov, April 2021 snapshot), NIST relevance judgments, all measurements, the Yankee AI app and its request format (captured live: `docs/yankee_kl_contract.txt`).
* Synthetic: the patients. TREC topics are case descriptions written by medical experts, not real people. No real patient data was used anywhere.

## Limits

Ranks trials for a clinician to read; it does not decide eligibility and is not a medical device. The index is the TREC judged pool (48,714 trials), not the full registry, so absolute scores are not comparable with published TREC runs. Trial statuses are from 2021 and there is no recruiting filter yet. Age and sex parsing is a regex. Laptop numbers are from one machine; on its 2017 CPU a chat answer takes minutes, almost all of it token generation.

## Licence

MIT. Data: ClinicalTrials.gov (public domain, U.S. NLM); TREC Clinical Trials topics and qrels (NIST, public). Models: BAAI/bge (MIT), NCBI MedCPT (licence "other", see its model card), Gemma 4 E2B GGUF (Apache-2.0 per its model card).

Built by Touko Ursin with AI agents (Claude).
