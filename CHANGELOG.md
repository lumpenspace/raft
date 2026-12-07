# Changelog

All notable changes to `raft-ft` (`raft`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.2.0] - 2026-12-07

### Added

- **CLI subparsers, `--version`, `raft status`, and `raft eval`**:
  - Replaced the flat root `ArgumentParser` with dedicated subparsers per command and per `raft fetch <source>`, so `raft <action> -h` and `raft fetch <source> -h` display only relevant options and reject invalid flags per command.
  - Added top-level `-V` / `--version`.
  - Added `raft status [--json]` to inspect project layout, target name, thinking mode, corpus document count and date range, chunks, embedding status, transcript and exchange counts (with date range and context breakdown), finetune example count, recorded models, and active endpoint environment variables.
  - Added `raft eval [--model]` standalone CLI command to run stored test questions against the finetuned persona.
  - Added `raft init [dir] --target NAME` to set the persona target at initialization time.
  - Added `raft fetch file --file <path> [--role corpus|conversation] [--date YYYY-MM-DD] [--context TEXT] [--url URL]` (with glob expansion and repeatable `--file`) for scripted local corpus and interview transcript imports.
  - Added a zero-dependency **scraped tweets list importer** (`raft fetch tweets --file <path.csv|json|jsonl|txt>`, no `ariadne` required): imports JSON arrays/objects, JSONL, CSV, and plain text tweet lists; splits tweets with reply/parent context into dated conversations and standalone tweets into grounding memory (`--role auto|corpus|conversation`), with deduplication across re-imports.
  - Honored `--role conversation` (with `--date` and `--context` overrides) on `raft fetch url`, `raft fetch pdf`, `raft fetch rss`, and `raft fetch substack`, staging fetches in a temporary directory so interview text never leaks into the grounding corpus.
  - Added `--min-reply-chars N` to `raft fetch tweets` to filter out low-signal reply threads (e.g. link-only or one-word replies).
  - Added `--chunk-tokens` / `--overlap` flags to `raft chunk`, `--batch-size` / `--force` flags to `raft embed`, and `--resume` to `raft ft:gen`.
  - Wired up `--no-useful-check` in `raft ft:gen` and `raft bench:setup` through `MemoryManager` (previously declared on the CLI but unused).
  - Custom LoRA target module routing (`--lora-target-modules` via OPBDH, from PR #22).
- **Beginner-friendly `raft interactive` wizard**:
  - Rewrote `raft interactive` prompts in plain English ("Who is the person you'd like to simulate?", plain explanations of background memory vs. how they talk, running summary of queued sources, readiness hints, resume prompt in `prep`, and terminal vs. browser interview launch in `serve`).
  - Added "Scraped tweets list (CSV, JSON, JSONL, or plain text file)" directly to the interactive source picker alongside X/Bluesky, Substack, RSS, URL, PDF, local files, interview transcripts, and LessWrong/EA Forum.
  - Added optional date & setting prompts when importing interview transcripts in the wizard so historical interviews don't recall future writing.
- **Native Apple Silicon MLX training (`--target mlx`)**:
  - Added `src/raft/mlx_finetune.py` and the `mlx` optional dependency (`pip install 'raft-ft[mlx]'`) for training LoRA adapters directly via `mlx-lm` (`raft ft:run --model <id> --target mlx [--fuse]`), plus a fourth venue option in `raft interactive`.
  - Automatically splits `<think>...</think>` into `reasoning_content` + `content` when targeting chat templates that expect separate reasoning fields (e.g. Qwen3.5 / Qwen3.8), writes `lora_config.yaml` with prompt masking and gradient checkpointing enabled, and records `base_model` / `adapter_path` metadata in `metadata/state.json`.
- **Multi-turn interview serving (`raft serve`) and evaluation**:
  - Rebuilt `raft serve` around `InterviewSession`, supporting in-process MLX models/adapters (`--target mlx` or `RAFT_MLX_MODEL`), prefilled `<think>` recall over `/v1/completions`, and multi-turn `/v1/chat/completions` with full prior turn history (including prior `<think>` blocks) and `prev_answer` passed into retrieval.
  - Added invented-recall detection (`from YYYY-MM-DD:` lines fabricated while thinking) in `raft serve` and `raft eval`.
  - Added `--interviewer`, `--context`, `--save <path.md|path.json>`, `--temperature`, `--max-tokens`, and interactive slash commands (`/reset`, `/save`, `/history`, `/quit`).
  - Added `raft serve --web <port>` multi-turn web interview UI with collapsible Recall & Thinking panels, invented-recall warnings, Reset, and `.md` / `.json` transcript export.

### Changed

- **Chunked raw conversation structuring**: `structure_raw_conversation` now splits transcripts longer than `24,000` characters on clean paragraph/line boundaries with overlap and merges extracted exchanges with boundary deduplication instead of truncating after the first 24k chars.
- **Chronological, atomically checkpointed `ft:gen`**: `generate_finetune` now processes transcripts in chronological order (oldest first, regardless of file numbering) so earlier interviews become conversation memories for later threads, and writes `finetune.json` atomically after every conversation so `--resume` preserves progress. `generate_benchmark` also writes atomically.
- **Overlapping token-safe chunking**: `files_helper.split_into_chunks` defaults to `1024`-token chunks with `128`-token overlap (configurable via `RAFT_CHUNK_TOKENS` and `RAFT_CHUNK_OVERLAP` or CLI flags), splits overlong lines across token windows instead of truncating, routes progress logs to `stderr` via `hx`, and fails loudly on malformed input instead of swallowing exceptions.
- **Batched, resumable embeddings & Q+A memory vectors**: `store_grounding_embeddings` sends embeddings in configurable batches (`RAFT_EMBED_BATCH_SIZE`, default `64`), skips chunks already stored with `date_num` (unless `--force`), and uses SHA-1-keyed chunk and exchange IDs to eliminate title/prefix collisions. `MemoryManager.get_similar_extracts` now embeds `question + answer` when storing conversation memories.
- **Persona name resolution**: `MemoryManager.author_name` resolves the persona's display name from conversation metadata or `state.json`'s `target` instead of using the project directory slug; `raft ask` also passes target metadata and `--thinking`/`--model`.
- **Evaluation unblocked for MLX & local endpoints**: `flows.phase_eval` and `raft eval` now run test questions for OpenAI models, MLX models/adapters, and served `OPENAI_BASE_URL` endpoints.
- **Stdlib/stderr hygiene**: Routed `oai_finetune.py`, `files_helper.py`, and `embeddings_helpers.py` progress messages through `hx` (`stderr`), and removed the unused legacy `src/raft/chunker.py` duplicate.

### Fixed

- Fixed missing dates on imported transcripts defaulting to today's date (which broke temporal causality by letting historical interviews recall future writing); undated imports now stay `"unknown"` unless `--date` is given, and existing `context` fields are preserved on structured transcript imports.
- Fixed duplicate transcripts when re-running `raft fetch tweets`, `raft fetch lesswrong`, or `raft fetch file --role conversation` by deduplicating on `(url, exchanges)` fingerprints.
- Fixed `raft ft:run --target mlx` failing when `opbdh` was not installed by routing `--target mlx` before `load_opbdh()`.
- Fixed `prompt_manager` and `convo_structurer` caching `RAFT_LLM_MODEL`, `RAFT_REASONING_MODEL`, and `RAFT_EMBEDDING_MODEL` only at import time instead of honoring runtime environment overrides.

---

## [3.1.0]

- Unified `raft fetch <source>` CLI (`lesswrong`, `tweets`, `substack`, `rss`, `url`, `pdf`) with shared `--since`, `--until`, `--limit`, and `--role` flags.
- Non-interactive `raft fetch tweets --user <handle>` (X and Bluesky) and `--archive <export>`.

## [3.0.0]

- `raft lesswrong` standalone ForumMagnum importer and `examples/gwern` persona walkthrough.
- First PyPI release of the 3.x line (`raft-ft`).

## [2.9.0]

- `raft comment` CLI and `--web <port>` page for commenting on posts with prefilled `<think>` recall and invented-recall flagging.

## [2.8.0]

- RAFT rethought for thinking models (`docs/RAFT-2026.md`): recall + reply-anchored reasoning traces in `<think>`, dated single-conversation transcripts, conversation memories, quote-anchored recall, separate helper/embedding endpoints, and configurable token/pace limits.

## [2.7.0]

- LessWrong / EA Forum source, local MPS/CUDA training via `opbdh`, and configurable prep models.

## [2.5.0]

- Self-contained `raft init` persona projects (`raft.json`) and multi-source planning in `raft interactive`.

## [2.3.0]

- Five-phase resumable `raft interactive` wizard (`gather`, `prep`, `train`, `eval`, `serve`), RSS/URL/PDF sources, and `date_num` earlier-writings retrieval filter.

## [2.0.0]

- Guided `raft interactive`, `raft tweets` via `ariadne`, and HuggingFace GPU pod training via `opbdh`.
