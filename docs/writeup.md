# Trial Scout: private clinical-trial matching on a laptop with Chroma DB and Yankee AI

**Subtitle:** The patient note never leaves the PC: field-level chunks and hybrid search in Chroma DB, served to Yankee AI on 127.0.0.1.

**Team:** Touko Ursin (solo), university student (Aalto University), Helsinki, Finland. Built by Touko Ursin with AI agents (Claude).

**Links:** code (MIT) https://github.com/ToukoUrsin/trial-scout-local · vector DB + data https://www.kaggle.com/datasets/toukoursin/trial-scout-chroma-db-of-48714-clinical-trials · video (YouTube link added at submission)

---

## 1. The problem: the most private text there is

Matching a patient to a clinical trial means reading the patient's note against each trial's inclusion and exclusion criteria. That note holds diagnoses, medicines, age, sex and history: exactly the data that privacy law and hospital policy keep inside the hospital. Pasting it into a cloud chatbot is not an option for most clinicians, and the trial registry is too large to read by hand.

Trial Scout does the matching on the clinician's own Windows PC. A local Chroma DB holds 48,714 real ClinicalTrials.gov trials; Yankee AI, a privacy-first desktop agent, runs a local model and calls Trial Scout as a Knowledge library and as MCP tools. No part of the patient note is sent to any server outside the PC, which we check with a firewall block during the demo (section 6).

The same pattern fits any domain where the query is the secret: a lawyer's case facts against case law, a bank's customer file against product rules, a citizen's situation against public benefits.

## 2. Data (all public)

| | count | source |
|---|---|---|
| Trials indexed | 48,714 | ClinicalTrials.gov snapshot of 27 April 2021, as distributed by the TREC Clinical Trials track (trec-cds.org) |
| Patient descriptions | 125 (75 from 2021, 50 from 2022) | TREC Clinical Trials 2021 and 2022 topics (written by medical experts; synthetic, not real patients) |
| Relevance judgments | 71,226 | NIST qrels: 9,509 eligible, 9,055 excluded, 52,662 not relevant |

We index the union of all judged trials, so every judged trial can be retrieved and every retrieved trial has a label. This pool is much smaller than the full registry snapshot the track distributes, so our absolute nDCG values are not comparable with published TREC runs over the full corpus; every comparison in this writeup is between configurations on the same pool. The TREC patients are synthetic, which is why we can publish them; the method needs no patient data to build the index.

**Evaluation protocol.** All design choices (embedding model, chunking, exclusion penalty, fusion constant, re-ranking depth) are tuned on the 75 TREC 2021 patients only. The 50 TREC 2022 patients are held out and reported once. Metrics: nDCG@10 on the official graded labels (eligible = 2, excluded = 1, not relevant = 0) with exponential gain 2^label − 1, as in trec_eval, precision@10 counting only eligible trials, and recall@100. Differences use a paired bootstrap over patients (2,000 resamples).

## 3. Chunking: follow the structure of a trial record

Yankee AI's default indexing splits documents recursively into 1,000-character chunks with 200 characters of overlap. A trial record is not prose: it has a summary, a list of conditions, and two criteria lists that mean opposite things. A recursive chunk often mixes the end of the inclusion list with the start of the exclusion list, so "patients with diabetes" can match a trial that *excludes* diabetes.

**Eligibility-aware field chunking** gives each chunk exactly one field:

* `profile` (one chunk per trial): title, official title, conditions, keywords, interventions and brief summary, up to 2,500 characters
* `inclusion`: whole inclusion criteria grouped into chunks of at most 1,200 characters, never cut inside a criterion
* `exclusion`: the exclusion criteria, grouped the same way

Each criteria chunk starts with a context header (trial title, first conditions, and "Inclusion criteria:" or "Exclusion criteria:"), so a chunk is never anonymous. This gives 172,785 chunks instead of 271,497 recursive ones: fewer, because the long free-text detailed description is left out of the vectors (BM25 still indexes it).

A trial's dense score is its best `profile` or `inclusion` chunk; exclusion chunks do not add to it. We also tried *subtracting* λ times the best `exclusion` chunk, to push down trials whose exclusion list matches the patient. It hurt on 2021 at every λ (nDCG@10 λ 0: 0.408, λ 0.05: 0.370, λ 0.1: 0.286, λ 0.2: 0.218, λ 0.3: 0.214), so the shipped λ is 0.0. The reason is visible in the data: an eligible trial's exclusion list talks about the same disease as the patient ("prior chemotherapy for metastatic breast cancer"), so similarity to the exclusion list mostly measures being on topic, not being excluded. Telling "excluded" from "eligible" needs reading, which is the cross-encoder's job below; the exclusion chunks are still stored and shown to the clinician as the criterion to check.

## 4. Embedding models and retrieval pipeline

We compared four encoders, each with both chunkings, on a Kaggle T4 GPU:

| configuration | nDCG@10 2021 (tune) | nDCG@10 2022 (held out) | P@10 2022 | R@100 2022 |
|---|---|---|---|---|
| BM25 (no vectors) | 0.342 | 0.297 | 0.224 | 0.194 |
| Multilingual MiniLM L12 (Yankee default), recursive chunks | 0.194 | 0.192 | 0.154 | 0.124 |
| Multilingual MiniLM L12 (Yankee default), field chunks | 0.262 | 0.263 | 0.212 | 0.177 |
| BGE small en v1.5, recursive chunks | 0.349 | 0.392 | 0.306 | 0.258 |
| BGE small en v1.5, field chunks | 0.400 | 0.446 | 0.356 | 0.302 |
| BGE base en v1.5, recursive chunks | 0.346 | 0.411 | 0.324 | 0.295 |
| BGE base en v1.5, field chunks | 0.408 | 0.492 | 0.414 | 0.335 |
| MedCPT query/article, recursive chunks | 0.193 | 0.208 | 0.168 | 0.124 |
| MedCPT query/article, field chunks | 0.278 | 0.287 | 0.246 | 0.204 |

Field chunking helps every encoder on both years: +0.055 to +0.082 nDCG@10 on the held-out 2022 patients (Yankee AI's default MiniLM: 0.192 → 0.263). MedCPT, trained on PubMed search logs, did worse than the general BGE models here. A likely reason: its article encoder was trained on PubMed title + abstract pairs, and trial criteria lists look very different.

On top of the best dense model (`bge_base+field`) the pipeline adds:

1. **BM25 hybrid.** BM25 over the full trial text (k1 1.2, b 0.75, stemming), fused with the dense ranking by reciprocal-rank fusion (k = 100, tuned on 2021). Exact terms such as drug names and gene variants are where dense models slip.
2. **Demographic filter.** Age and sex are parsed from the note with a few local regular expressions (sex from how the note names the patient, "60-year-old man" or "74M", else from the majority of pronouns, so a mentioned wife or mother does not count; an earlier version gave the wrong sex for 7 of 125 patients, missed it for 2 and missed the age for 4; it was fixed before the final run; those errors were found by reading the parser output on all 125 notes, held-out ones included, so the 2022 notes were seen for this input-side fix, though no ranking choice was made on them) (age found for 125 of 125 patients, sex for 125). Trials whose age range or sex excludes the patient move below the rest. The same fields sit in Chroma metadata (section 5 explains why the server does not filter inside Chroma).
3. **Cross-encoder re-ranking.** The top candidates are re-scored by NCBI's MedCPT cross-encoder on the patient note against the trial profile and inclusion criteria. Depths 10, 20 and 50 were tried on 2021.

| configuration | nDCG@10 2021 (tune) | nDCG@10 2022 (held out) | P@10 2022 | R@100 2022 |
|---|---|---|---|---|
| Yankee default (MiniLM, recursive) | 0.194 | 0.192 | 0.154 | 0.124 |
| best dense (bge_base+field) | 0.408 | 0.492 | 0.414 | 0.335 |
| hybrid | 0.454 | 0.505 | 0.406 | 0.317 |
| hybrid+filter | 0.476 | 0.539 | 0.448 | 0.310 |
| hybrid+filter+rerank10 | 0.493 | 0.539 | 0.448 | 0.310 |
| hybrid+filter+rerank20 | 0.515 | 0.579 | 0.484 | 0.310 |
| **hybrid+filter+rerank50** (final) | 0.532 | 0.608 | 0.528 | 0.310 |

The final pipeline, picked on 2021 alone, is `hybrid+filter+rerank50`. On the held-out 2022 patients it reaches nDCG@10 0.608 and P@10 0.528, against 0.192 and 0.154 for Yankee AI's default (MiniLM, recursive chunks) and 0.297 for BM25. The paired bootstrap difference against Yankee's default on 2022 is +0.416 (95% CI +0.339 to +0.487); against BM25 it is +0.311 (+0.250 to +0.376).

![Ablation](fig_ablation.png)

**Pool bias check.** The TREC judgments come from pooling the runs of the track's teams, so a system unlike those runs retrieves more unjudged trials, which count as not relevant. On 2022, 50.8% of the Yankee-default baseline's top 10 are judged for that patient, against 95.8% for the final pipeline. With unjudged trials removed from each ranking before scoring (condensed lists, Sakai 2007; `tools/condensed.py`), the final pipeline scores 0.615 against 0.290 for the baseline and 0.458 for BGE base with recursive chunks, a stronger baseline using one of Yankee AI's own embedding options. So part of the headline gap over the MiniLM default is pool bias, and the gain over the strongest built-in-model baseline is the more conservative figure. Because the server returns three trials to Yankee AI by default, we also report P@3 (share of the top 3 that NIST labelled eligible): 0.547 for the final pipeline, 0.553 for the laptop setting (re-rank 20), 0.320 for BGE base recursive and 0.153 for the default.

## 5. Chroma DB engineering

* **Collection.** `trials_M16` in Chroma 1.0.20, cosine space, 172,785 vectors from `bge_base+field`, stored with the chunk text. Persisted size 2,421 MB on disk after SQLite VACUUM (3,785 MB as first written, which still held the deleted M 32 build).
* **Metadata per chunk.** `nct_id`, `field` (profile / inclusion / exclusion), `gender`, `min_age`, `max_age` (missing limits stored as -1 and 999 so range filters work), `status`, `phase`, `title`. IDs are `NCT…#chunk`.
* **HNSW build.** We built the index twice on Kaggle, M 16 with ef_construction 100 and M 32 with ef_construction 200, both created with ef_search 100 (a value given at creation applies; see the pitfall below), and measured recall@50 against exact search over the same vectors for all 125 patients:

| build | recall@50 vs exact (ef_search 100) | median ms | build time |
|---|---|---|---|
| M 16, ef_construction 100 | 0.950 | 2.3 | 347 s |
| M 32, ef_construction 200 | 0.975 | 2.6 | 446 s |

  M 32 finds more of the exact top 50 but builds slower and stores a larger graph (M and ef_construction were raised together, so the gain belongs to the pair, not to M alone). We ship M 16 and buy recall with ef_search instead.
* **ef_search, and a Chroma pitfall.** In Chroma 1.0.20, `collection.modify(configuration={"hnsw": {"ef_search": ...}})` stores the new value at once, but an index that is already loaded keeps searching with the old one until the collection is opened again. Our first sweep on Kaggle therefore got the same recall at every ef_search. Measured again on the laptop, once without and once with reopening the client after each change:

| ef_search | recall@50, ef set without reload | recall@50, index reopened | median ms (reopened) |
|---|---|---|---|
| 10 | 0.984 | 0.877 | 3.4 |
| 50 | 0.984 | 0.877 | 3.5 |
| 100 | 0.984 | 0.947 | 3.9 |
| 200 | 0.984 | 0.984 | 5.0 |
| 400 | 0.984 | 0.995 | 6.7 |

  ef_search 10 and 50 give the same result because hnswlib searches with max(ef_search, k) and k is 50 here. The shipped setting is ef_search 200: recall@50 0.984 at 5.0 ms (ef_search 400 reaches 0.995 at 6.7 ms). The Trial Scout server sets it and then reopens the collection. Because the server asks Chroma for the top 1000 chunks, its own searches run with an effective ef of 1000; the setting matters most for small-k lookups.
* **Metadata filter: measured, then not used for search.** The same top-50 query with a `where` clause on field, sex and age range took 1,436 ms median on Kaggle, against 2.3 ms without it: in local Chroma the metadata filter is resolved in its SQLite store before the vector search, and range filters over 172,785 rows are slow. So the server applies the age and sex check in Python after retrieval (it is also a soft filter: trials that do not fit move down rather than disappear, in case the note's age or sex was misread). The metadata stays in Chroma for exact lookups and for other clients.

![HNSW](fig_hnsw.png)

## 6. Integration with Yankee AI

![Architecture: Yankee AI, the Trial Scout server and the local model, all on 127.0.0.1](fig_architecture.png)

Yankee AI v1.0.4 is a desktop chat app that runs a local GGUF model (we used Gemma 4 E2B instruct, Q4_K_M, 3.1 GB) and offers two ways to plug in outside retrieval. Trial Scout uses both.

**Knowledge library (POST /search).** Yankee AI's chat front end calls every enabled library with `POST {base}/search` and body `{"query": ..., "top_k": 5}`, then puts each result's `text` into the prompt as a numbered source with a citation instruction. We captured this request live from the app with a logging server (the request is in the repo). `trial_scout_server.py` (FastAPI, bound to 127.0.0.1 only) answers it with the full pipeline above and returns, per trial: NCT id and title, status and phase, sex and age limits with a yes/no "patient fits" flag, conditions, the best-matching passage, the closest exclusion criterion to check, and the registry link, in plain ASCII and about 160 characters of passage per trial, so the prompt stays short. By default the server returns at most 3 trials per call (`--max-results`), again to keep the prompt within what the laptop handles. The model then answers with numbered citations to real NCT ids, and Yankee AI lists the library under Sources.

**MCP connector.** The same server speaks MCP over HTTP at `/mcp` (JSON-RPC `initialize`, `tools/list`, `tools/call`), added in Yankee AI under Connectors → Custom → Remote Endpoint as `http://127.0.0.1:8765/mcp`; the app reports three tools ready: `search_trials`, `get_trial` (inclusion and exclusion text) and `check_exclusions` (the exclusion criteria that share terms with the patient summary). `trial_scout_mcp.py` offers the same tools over stdio for other MCP clients; in Yankee AI 1.0.4 a stdio connector with command `python` starts the app's own bundled executable instead of Python, so the HTTP endpoint is the route that works there. Yankee AI first asks the model whether to call a tool; in our tests it called them for direct requests ("Look up NCT00080366") but rarely on its own for a patient note, so the Knowledge library carries the main demo and the video shows no MCP tool call.

**Model runtime.** On the demo laptop, Yankee AI's built-in Native Local runtime (llama-cpp-python with a 4,096-token context) stopped with a native exception (0xe06d7363) on every prompt over about 2,100 tokens, also for a plain long message with no library attached, and every chat failed after that until the app was restarted. With the app's default five library results, the Knowledge-library prompt (sources plus the app's citation rules) went past that limit. We kept the same model file and ran it in llama.cpp's `llama-server` (build b13023) with an 8,192-token context, behind `server/ollama_shim.py`, a 100-line standard-library adapter that answers the few Ollama endpoints Yankee AI's built-in Ollama provider calls. Yankee AI still builds the prompt, calls the library, adds the citation rules and renders the answer and sources; only token generation runs in a different local process. In the recorded demo the wait had two parts. Because a connector was enabled, Yankee AI first asked the model whether to use a tool (518 prompt and 456 output tokens, 185 s). Then came the library chat: a 1,944-token prompt read at 61 tokens/s and a 1,071-token answer generated at 2.45 tokens/s (468 s), on a CPU that another program on the same PC was also using. Send to finished answer took 696 s. Token generation on this CPU is the bottleneck, not retrieval; the video cuts and speeds up that wait and says so on screen.

**What the demo returned.** For TREC 2022 patient 38, the library returned NCT00223743, NCT00080366 and NCT00646451 (Yankee AI sends the whole chat message as the query, including the closing question, so the order differs slightly from the benchmark run, which uses the note alone). The NIST assessors labelled all 3 of them eligible (label 2) for this patient. All three are Completed in the April 2021 snapshot, so a clinic would need a current registry copy and a recruiting filter (status is already in the Chroma metadata). The model's own reading of the criteria is not reliable: it called NCT00223743 a match while quoting a 'tremor for at least one year' criterion that the note (tremor for a few months) does not meet. Trial Scout's job is to put the right trials and the exact passages in front of the clinician, who checks the criteria.

**Privacy check.** During the demo, Windows Defender Firewall rules block all outbound traffic for Yankee AI (app, backend and its WebView2 runtime), for the Python running Trial Scout and the adapter, and for `llama-server`; the Trial Scout models load from the local cache with `HF_HUB_OFFLINE=1`. Search and chat keep working (Yankee AI's own telemetry upload fails, as its log shows), and a connection snapshot taken in the recorded session (while the note was being typed, before it was sent) shows only connections to 127.0.0.1 (`results/privacy_check.txt`). The server and the adapter log timings and token counts, never the note.

**End to end on a laptop.** The demo machine is a Dell Precision 5520 from 2017 (Intel Core i7-7820HQ, 4 cores, 16 GB RAM; everything runs on the CPU). A BERT-size cross-encoder over 50 candidates is too slow on that CPU for a chat, so the laptop server re-ranks the top 20 (`--rerank-depth`; on the Kaggle GPU this setting scored 0.579 on 2022 against 0.608 for 50). Called over HTTP exactly as Yankee AI calls it, the running server scores nDCG@10 0.576 on the 2022 patients (0.537 on all 125), with median latency 14,051 ms per patient (15,414 ms p95), most of it in the cross-encoder.

## 7. Challenges

* **CORS.** Yankee AI calls libraries from its WebView (origin `http://tauri.localhost`) with a JSON body, so the browser first sends a CORS preflight. A server without it gets no request at all and the app shows no error; we found this with the logging server.
* **Fixed top_k.** The app always asks for 5 results, whatever the Top K setting, so the first few have to be right; that is why re-ranking matters.
* **Prompt length on the laptop.** The native runtime failed above about 2,100 prompt tokens (section 6). We found the limit by sending plain messages of growing length, then moved generation to `llama-server` with the same model file and cut the result text to the facts a clinician needs.
* **Custom providers.** Yankee AI's Custom Provider setting sends requests through the app's WebView HTTP layer, which in 1.0.4 refuses `http://` addresses ("url not allowed on the configured scope"), so a local OpenAI-compatible server cannot be added there. The Ollama provider goes through the app's own backend, which is why the adapter imitates Ollama.
* **Model size.** Yankee AI's model browser picked a 15 GB BF16 file when a repository had no Q4_K_M build, which a 16 GB laptop cannot load. A 3.1 GB Q4_K_M Gemma 4 E2B build works.
* **ef_search needs a reload.** See section 5: the setting is stored but not applied to a loaded index, so a sweep that does not reopen the collection measures nothing.
* **CPU budget.** Re-ranking is the expensive step on a laptop; the server exposes the depth as a flag and reports per-stage timings.
* **Collections vs. a library server.** Yankee AI's Collections can import a Chroma archive built with one of its built-in embedding models (BGE base is one of them), but then search is plain vector search. Field chunks with BGE base alone score 0.492 on 2022; BM25 fusion, the age/sex check and the cross-encoder bring that to 0.608. Those steps need code next to the index, so Trial Scout serves its own Chroma DB as a Knowledge library.

## 8. Limits

The patients are synthetic TREC cases and the registry is the April 2021 snapshot, so statuses are out of date and there is no recruiting filter yet. The index is the TREC judged pool, not the whole registry (section 2). The 'Yankee AI default' baseline is our re-implementation of the app's default embedding model and recursive chunk size in the Kaggle notebook, not a run through the app's own Collections. Small steps in the ablation (for example re-ranking the top 10, +0.001) are within noise on 50 patients; only the final-vs-baseline differences carry bootstrap intervals. On the 2017 demo laptop one chat answer takes minutes, almost all of it token generation. Trial Scout ranks trials for a clinician to read; it does not decide eligibility and is not a medical device. Age and sex come from regular expressions and can miss unusual phrasing. The laptop numbers are from one machine.

## 9. Reproduce

1. Kaggle notebook `trial-scout-prep` downloads the TREC topics, qrels and the ClinicalTrials.gov snapshot and writes `trials.jsonl`, `topics.jsonl`, `qrels.tsv`.
2. Kaggle notebook `trial-scout-bench` (T4) runs every experiment above, writes `numbers.json`, all run files, the Chroma DB and the BM25 index.
3. On the PC: `pip install -r server/requirements.txt`, download the dataset, `python server/trial_scout_server.py --data DATA`, add `http://127.0.0.1:8765` as a Knowledge library in Yankee AI, add `http://127.0.0.1:8765/mcp` as a Remote Endpoint connector. If the built-in model fails on long prompts, run `llama-server -m <the same .gguf> -c 8192 --port 8081 --jinja` and `python server/ollama_shim.py`, then pick Ollama → gemma-4-e2b-it (llama.cpp) in Settings → Models & Retrieval. `tools/eval_server.py` reproduces the laptop numbers.

Every number in this writeup is generated from `numbers.json` by `tools/render_docs.py`.

**Licences.** Trial Scout code: MIT. Chroma: Apache 2.0. BGE models: MIT. The MedCPT cross-encoder is a United States Government Work released by NCBI with no restriction on use (public-domain notice in github.com/ncbi/MedCPT), so it does not limit commercial use. TREC topics and qrels and the ClinicalTrials.gov records are public.
