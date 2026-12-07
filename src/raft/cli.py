"""
This module contains the main CLI functionality for the RAFT project.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
from typing import Any, List, Tuple

from raft import (
    __version__,
    embeddings_helpers,
    files_helper,
    generate_finetune,
    memories,
    oai_finetune,
)

FETCH_SOURCES = ["lesswrong", "tweets", "substack", "rss", "url", "pdf", "file"]

# `raft lesswrong` and `raft tweets` (3.0) became `raft fetch <source>` in 3.1.
LEGACY_FETCH_ACTIONS = ("lesswrong", "tweets")


def action_doc() -> str:
    """
    Return a string describing available actions for the CLI.

    Returns:
        str: Description of available actions.
    """
    return """
The following actions are available:

- init: Initialize a persona project in the current or specified directory (--target NAME).
- status: Inspect the project's corpus, chunks, conversations, models, and active endpoints.
- interactive: Guided session in five phases: gather, prep, train, eval, serve.
- fetch <source>: Import one source into the project. Sources:
    lesswrong  a LessWrong / EA Forum user: --user <handle> (--forum, --min-karma,
               --no-older-comments)
    tweets     X / Bluesky through ariadne: --user <handle> (a dotted handle is Bluesky)
               or --archive <X export>; --network x|bluesky|both; --min-reply-chars N;
               or --file <scraped CSV/JSON/JSONL/TXT> (no ariadne required)
    substack   a whole publication: --blog <subdomain>
    rss        a blog, RSS or Atom feed: --url <feed or site> (--no-full-pages)
    url        one web page: --url <page>
    pdf        PDF files: --file <path> (repeatable)
    file       local transcripts, chat logs, text or JSONL files: --file <path> (repeatable)
  Shared: --since / --until YYYY-MM-DD; --limit N (newest N; lesswrong defaults to 200);
  --role auto|corpus|conversation; --date YYYY-MM-DD / --context "..." for interviews.
- chunk: Split the corpus into overlapping chunks (--chunk-tokens, --overlap).
- embed: Embed chunks in batches and store them in Chroma (--batch-size, --force).
- ft:gen: Generate finetune examples (--thinking, --resume, --no-useful-check,
  --recheck-traces, --rewrite-traces).
- ft:run: Run the finetune job (OpenAI API, GPU pod / MPS / CUDA via opbdh, or
  Apple Silicon via `--target mlx`).
- bench:setup: Generate the benchmark dataset (--thinking).
- eval: Run stored test questions against the finetuned persona.
- ask: Ask a single retrieval-augmented question (--question, --model, --thinking).
- serve: Interview / chat with the finetuned persona (--interviewer, --context,
  --save <file.md|json>, --web <port>). Supports MLX, /v1/completions, and chat APIs.
- comment: Have the persona comment on a post (--source <url|file>, or --web <port>).

Run `raft <action> -h` or `raft fetch <source> -h` for command-specific options.
"""


cmds = [
    "init",
    "status",
    "interactive",
    "fetch",
    "chunk",
    "embed",
    "ft:gen",
    "ft:run",
    "bench:setup",
    "eval",
    "ask",
    "serve",
    "comment",
]


def _add_dataset_name(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "name",
        nargs="?",
        default="",
        help="Dataset name (only needed outside a Raft project directory).",
    )


def _add_shared_fetch_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--since",
        default="",
        help="Only include records written on or after this day (YYYY-MM-DD).",
    )
    subparser.add_argument(
        "--until",
        default="",
        help="Only include records written on or before this day (YYYY-MM-DD).",
    )
    subparser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Keep the newest N (conversations for lesswrong/tweets, documents otherwise).",
    )


def _add_interview_override_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--date",
        default="",
        help="Override conversation date (YYYY-MM-DD) when importing as conversation.",
    )
    subparser.add_argument(
        "--context",
        default="",
        help="Setting description (e.g. 'an interview') when importing as conversation.",
    )


def build_parser() -> Tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Build the CLI parser with per-command and per-source subparsers."""
    parser = argparse.ArgumentParser(
        prog="raft",
        description="RAFT: Retrieval-Augmented Fine-Tuning — build persona datasets and finetune models on them.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=action_doc(),
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="action",
        required=True,
        metavar="action",
        help="The action to perform; see below for details.",
    )

    # init
    p_init = subparsers.add_parser("init", help="Initialize a persona project.")
    _add_dataset_name(p_init)
    p_init.add_argument("--target", default="", help="Name of the person to emulate.")

    # status
    p_status = subparsers.add_parser("status", help="Inspect dataset/project status.")
    _add_dataset_name(p_status)
    p_status.add_argument("--json", action="store_true", help="Output JSON instead of text.")

    # interactive
    p_inter = subparsers.add_parser("interactive", help="Run the guided 5-phase wizard.")
    _add_dataset_name(p_inter)

    # fetch <source>
    p_fetch = subparsers.add_parser(
        "fetch",
        help="Import one source into the dataset.",
        description=f"Import one source ({', '.join(FETCH_SOURCES)}).",
    )
    fetch_sub = p_fetch.add_subparsers(
        dest="source",
        required=True,
        metavar="source",
        help=f"Source to import: {', '.join(FETCH_SOURCES)}.",
    )

    # fetch lesswrong
    p_lw = fetch_sub.add_parser("lesswrong", help="Import a LessWrong / EA Forum user.")
    _add_dataset_name(p_lw)
    p_lw.add_argument("--user", default="", help="Forum username or profile slug.")
    p_lw.add_argument(
        "--forum",
        default="lesswrong",
        help="'lesswrong' (default), 'eaforum', or a ForumMagnum base URL.",
    )
    p_lw.add_argument("--conversations", type=int, default=None, help="3.0 alias for --limit.")
    p_lw.add_argument("--min-karma", type=int, default=None, help="Skip comments scored below this.")
    p_lw.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="auto",
        help="Feed grounding (corpus), conversations, or both (auto).",
    )
    p_lw.add_argument(
        "--no-older-comments",
        action="store_true",
        help="Leave comments beyond conversations out of the grounding corpus.",
    )
    _add_shared_fetch_flags(p_lw)

    # fetch tweets
    p_tw = fetch_sub.add_parser("tweets", help="Import X / Bluesky posts and reply threads via ariadne.")
    _add_dataset_name(p_tw)
    p_tw.add_argument("--user", default="", help="X handle or dotted Bluesky handle.")
    p_tw.add_argument("--archive", default="", help="X archive export (zip or folder).")
    p_tw.add_argument(
        "--file",
        action="append",
        default=[],
        help="Scraped tweets list (CSV, JSON, JSONL, or TXT; repeatable; no ariadne required).",
    )
    p_tw.add_argument(
        "--network",
        choices=["x", "bluesky", "both"],
        default="",
        help="Network --user is on (guessed from handle when omitted).",
    )
    p_tw.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="auto",
        help="Feed grounding (corpus), conversations, or both (auto).",
    )
    p_tw.add_argument(
        "--min-reply-chars",
        type=int,
        default=0,
        help="Skip tweet conversation threads whose longest reply body is shorter than N chars.",
    )
    _add_shared_fetch_flags(p_tw)

    # fetch substack
    p_sub = fetch_sub.add_parser("substack", help="Import a Substack publication.")
    _add_dataset_name(p_sub)
    p_sub.add_argument("--blog", default="", help="Substack subdomain (e.g. garymarcus).")
    p_sub.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="corpus",
        help="Import as grounding documents (corpus) or extract conversations.",
    )
    _add_shared_fetch_flags(p_sub)
    _add_interview_override_flags(p_sub)

    # fetch rss
    p_rss = fetch_sub.add_parser("rss", help="Import an RSS/Atom feed (or site with feed link).")
    _add_dataset_name(p_rss)
    p_rss.add_argument("--url", default="", help="Feed or site URL.")
    p_rss.add_argument(
        "--no-full-pages",
        action="store_true",
        help="Keep teaser entries as-is instead of fetching full pages.",
    )
    p_rss.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="corpus",
        help="Import as grounding documents (corpus) or extract conversations.",
    )
    _add_shared_fetch_flags(p_rss)
    _add_interview_override_flags(p_rss)

    # fetch url
    p_url = fetch_sub.add_parser("url", help="Import a single web page or interview URL.")
    _add_dataset_name(p_url)
    p_url.add_argument("--url", default="", help="Page URL.")
    p_url.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="corpus",
        help="Import as grounding document (corpus) or extract interview exchanges (conversation).",
    )
    _add_shared_fetch_flags(p_url)
    _add_interview_override_flags(p_url)

    # fetch pdf
    p_pdf = fetch_sub.add_parser("pdf", help="Import one or more PDF files.")
    _add_dataset_name(p_pdf)
    p_pdf.add_argument("--file", action="append", default=[], help="PDF path (repeatable).")
    p_pdf.add_argument(
        "--role",
        choices=["auto", "corpus", "conversation"],
        default="corpus",
        help="Import as grounding documents (corpus) or extract interview exchanges (conversation).",
    )
    _add_shared_fetch_flags(p_pdf)
    _add_interview_override_flags(p_pdf)

    # fetch file
    p_file = fetch_sub.add_parser("file", help="Import local text, JSON, JSONL, or transcript files.")
    _add_dataset_name(p_file)
    p_file.add_argument(
        "--file",
        action="append",
        default=[],
        help="File path or glob (repeatable).",
    )
    p_file.add_argument(
        "--role",
        choices=["corpus", "conversation"],
        default="corpus",
        help="Import into grounding corpus or as conversation transcript(s).",
    )
    p_file.add_argument("--url", default="", help="Source URL metadata override.")
    _add_shared_fetch_flags(p_file)
    _add_interview_override_flags(p_file)

    # chunk
    p_chunk = subparsers.add_parser("chunk", help="Split the grounding corpus into chunks.")
    _add_dataset_name(p_chunk)
    p_chunk.add_argument("--chunk-tokens", type=int, default=None, help="Max tokens per chunk (default 1024).")
    p_chunk.add_argument("--overlap", type=int, default=None, help="Token overlap between chunks (default 128).")

    # embed
    p_embed = subparsers.add_parser("embed", help="Embed corpus chunks into ChromaDB.")
    _add_dataset_name(p_embed)
    p_embed.add_argument("--batch-size", type=int, default=None, help="Chunks per embedding API call (default 64).")
    p_embed.add_argument("--force", action="store_true", help="Re-embed all chunks instead of resuming.")

    # ft:gen
    p_ftgen = subparsers.add_parser("ft:gen", help="Generate finetuning examples from conversations + recall.")
    _add_dataset_name(p_ftgen)
    p_ftgen.add_argument("--oai", action="store_true", help="Only build OpenAI/chat JSONL from existing generic file.")
    p_ftgen.add_argument("--generic", action="store_true", help="Only build generic finetune JSON file.")
    p_ftgen.add_argument("--thinking", action="store_true", help="Format with <think> recall + reasoning traces.")
    p_ftgen.add_argument("--recheck-traces", action="store_true", help="Re-judge and rewrite failing reasoning traces.")
    p_ftgen.add_argument("--rewrite-traces", action="store_true", help="Rewrite and judge all reasoning traces afresh.")
    p_ftgen.add_argument("--no-useful-check", action="store_true", help="Skip the summarizer usefulness check.")
    p_ftgen.add_argument("--resume", action="store_true", help="Resume an interrupted ft:gen run.")

    # ft:run
    p_ftrun = subparsers.add_parser(
        "ft:run",
        help="Run a finetune job (OpenAI API, opbdh GPU/MPS/CUDA, or `--target mlx`).",
    )
    _add_dataset_name(p_ftrun)
    p_ftrun.add_argument("--model", default="", help="OpenAI id or HuggingFace/MLX org/name.")
    p_ftrun.add_argument("--no-interactive", action="store_true", help="Never prompt; use flags and config only.")

    # bench:setup
    p_bench = subparsers.add_parser("bench:setup", help="Generate benchmark dataset files.")
    _add_dataset_name(p_bench)
    p_bench.add_argument("--oai", action="store_true", help="Only build benchmark OpenAI JSONL from generic file.")
    p_bench.add_argument("--generic", action="store_true", help="Only build generic benchmark JSON file.")
    p_bench.add_argument("--thinking", action="store_true", help="Format benchmark for thinking models.")
    p_bench.add_argument("--no-useful-check", action="store_true", help="Skip the summarizer usefulness check.")

    # eval
    p_eval = subparsers.add_parser("eval", help="Run stored test questions against the trained persona.")
    _add_dataset_name(p_eval)
    p_eval.add_argument("--model", default="", help="Model id or path (defaults to latest recorded model).")

    # ask
    p_ask = subparsers.add_parser("ask", help="Ask a single retrieval-augmented question.")
    _add_dataset_name(p_ask)
    p_ask.add_argument("--question", default=None, help="Question to ask the persona.")
    p_ask.add_argument("--model", default="", help="Model id (defaults to latest recorded model or gpt-4-turbo).")
    p_ask.add_argument("--thinking", action="store_true", help="Format prompt for a thinking persona.")

    # serve
    p_serve = subparsers.add_parser("serve", help="Interview / chat with the finetuned persona.")
    _add_dataset_name(p_serve)
    p_serve.add_argument("--model", default="", help="Model id or MLX path (defaults to latest recorded model).")
    p_serve.add_argument("--interviewer", default="Interviewer", help="Interviewer name in the system prompt.")
    p_serve.add_argument("--context", default="an interview", help="Conversation setting description.")
    p_serve.add_argument("--save", default="", help="Auto-save the interview transcript to a .md or .json file.")
    p_serve.add_argument("--web", type=int, default=0, help="Serve a multi-turn interview web UI on this port.")
    p_serve.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    p_serve.add_argument("--max-tokens", type=int, default=1400, help="Max generated tokens per turn.")

    # comment
    p_comment = subparsers.add_parser("comment", help="Have the persona comment on a post.")
    _add_dataset_name(p_comment)
    p_comment.add_argument("--source", default="", help="Post URL (LessWrong, EA Forum, any page) or file path.")
    p_comment.add_argument("--model", default="", help="MLX model dir or served model id.")
    p_comment.add_argument("--web", type=int, default=0, help="Serve a comment web UI on this port.")
    p_comment.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    p_comment.add_argument("--max-tokens", type=int, default=1400, help="Max generated tokens.")

    return parser, p_ftrun


def main() -> None:
    """
    Main function to handle CLI arguments and execute corresponding actions.
    """
    parser, ft_run_parser = build_parser()

    argv = list(sys.argv[1:])
    if argv and argv[0] in LEGACY_FETCH_ACTIONS:
        from . import hx

        hx.warn(f"`raft {argv[0]}` is now `raft fetch {argv[0]}`")
        argv.insert(0, "fetch")

    if argv and argv[0] == "fetch":
        if len(argv) < 2 or (
            argv[1] not in FETCH_SOURCES and argv[1] not in ("-h", "--help")
        ):
            parser.error(f"fetch needs a source: {', '.join(FETCH_SOURCES)}")

    extra: List[str] = []
    if argv and argv[0] == "ft:run":
        ours, passthrough = split_passthrough(argv[1:], ft_run_parser)
        args, extra_known = parser.parse_known_args(["ft:run", *ours])
        extra = passthrough + extra_known
    else:
        args = parser.parse_args(argv)

    source = getattr(args, "source", "") or ""
    if args.action == "fetch":
        for flag in ("since", "until"):
            raw = getattr(args, flag, "")
            if raw and not _iso_day(raw):
                parser.error(f"--{flag} must be a day, YYYY-MM-DD, not {raw!r}")
            setattr(args, flag, _iso_day(raw))
        if getattr(args, "since", "") and getattr(args, "until", "") and args.since > args.until:
            parser.error("--since is later than --until")
        if getattr(args, "date", ""):
            normalized_date = _iso_day(args.date)
            if not normalized_date:
                parser.error(f"--date must be a day, YYYY-MM-DD, not {args.date!r}")
            args.date = normalized_date
        if args.limit is None and getattr(args, "conversations", None) is not None:
            args.limit = args.conversations

    name = getattr(args, "name", "") or ""

    from .project import ProjectError, dataset_paths, find_project, initialize_project

    try:
        if args.action == "init":
            project, created = initialize_project(name or ".", target=args.target)
            print(f"{'Created' if created else 'Opened'} Raft project: {project.root}")
            return
        dataset = dataset_paths(name) if name else find_project()
    except ProjectError as exc:
        parser.error(str(exc))
    if dataset is None and not (args.action == "interactive" or source == "tweets"):
        parser.error(f"the '{args.action}' action requires a dataset name or a Raft project (raft init)")

    if args.action == "interactive":
        from .flows import run_interactive

        run_interactive(dataset)
    elif args.action == "status":
        run_status(dataset, as_json=args.json)
    elif args.action == "fetch":
        run_fetch(parser, dataset, source, args)
    elif args.action == "chunk":
        if args.chunk_tokens is not None or args.overlap is not None:
            files_helper.chunker(dataset, max_tokens=args.chunk_tokens, overlap=args.overlap)
        else:
            files_helper.chunker(dataset)
    elif args.action == "embed":
        if args.batch_size is not None or args.force:
            embeddings_helpers.store_grounding_embeddings(
                dataset, batch_size=args.batch_size, force=args.force
            )
        else:
            embeddings_helpers.store_grounding_embeddings(dataset)
    elif args.action == "ft:gen":
        thinking = _thinking_mode(dataset, args.thinking or args.recheck_traces or args.rewrite_traces)
        gen_kwargs: dict[str, Any] = {"thinking": thinking}
        if args.no_useful_check:
            gen_kwargs["no_useful_check"] = True
        if args.resume:
            gen_kwargs["resume"] = True
        if args.recheck_traces or args.rewrite_traces:
            generate_finetune.recheck_traces(dataset, regenerate="all" if args.rewrite_traces else "recall")
            if not args.generic:
                oai_finetune.create_openai_finetune_file(dataset, thinking=True)
        elif args.oai:
            oai_finetune.create_openai_finetune_file(dataset, thinking=thinking)
        elif args.generic:
            generate_finetune.generate_finetune(dataset, **gen_kwargs)
        else:
            generate_finetune.generate_finetune(dataset, **gen_kwargs)
            oai_finetune.create_openai_finetune_file(dataset, thinking=thinking)
    elif args.action == "ft:run":
        from .hf_finetune import is_openai_finetunable, run_hf_finetune
        from .interactive import ask
        from .state import record_finetuned_model

        model = args.model
        if not model and not args.no_interactive:
            model = ask(
                "Model to finetune (OpenAI id or huggingface org/name)",
                "gpt-4o-mini-2024-07-18",
            )

        if is_openai_finetunable(model):
            if extra:
                parser.error(
                    "opbdh flags only apply to huggingface models: "
                    f"{' '.join(extra)}"
                )
            model_id = oai_finetune.run_oai_finetune(dataset, model=model)
            if model_id:
                record_finetuned_model(dataset, model_id, "openai")
        else:
            adapter = run_hf_finetune(
                dataset,
                model,
                opbdh_args=extra,
                interactive=not args.no_interactive,
            )
            if adapter:
                backend = "mlx" if _has_mlx_target(extra) else "hf"
                record_finetuned_model(dataset, adapter, backend)
    elif args.action == "bench:setup":
        thinking = _thinking_mode(dataset, args.thinking)
        bench_kwargs: dict[str, Any] = {"thinking": thinking}
        if args.no_useful_check:
            bench_kwargs["no_useful_check"] = True
        if args.oai:
            oai_finetune.create_openai_finetune_file(dataset, "benchmark", thinking=thinking)
        elif args.generic:
            generate_finetune.generate_benchmark(dataset, **bench_kwargs)
        else:
            generate_finetune.generate_benchmark(dataset, **bench_kwargs)
            oai_finetune.create_openai_finetune_file(dataset, "benchmark", thinking=thinking)
    elif args.action == "eval":
        from .serve import run_eval

        run_eval(dataset, model=args.model)
    elif args.action == "serve":
        from .serve import run_serve

        serve_kwargs: dict[str, Any] = {"model": args.model}
        if args.interviewer != "Interviewer":
            serve_kwargs["interviewer"] = args.interviewer
        if args.context != "an interview":
            serve_kwargs["context"] = args.context
        if args.save:
            serve_kwargs["save"] = args.save
        if args.web:
            serve_kwargs["web"] = args.web
        if args.temperature != 0.7:
            serve_kwargs["temperature"] = args.temperature
        if args.max_tokens != 1400:
            serve_kwargs["max_tokens"] = args.max_tokens
        run_serve(dataset, **serve_kwargs)
    elif args.action == "comment":
        from .comment import run_comment

        run_comment(dataset, source=args.source, model=args.model, web=args.web)
    elif args.action == "ask":
        if args.question is None:
            print("Please provide a question using the --question argument.")
        else:
            from . import state
            from .memories import MetaDataKeyEnum

            meta = state.load_meta(dataset)
            target = meta.get("target") or dataset.name
            thinking = bool(args.thinking or meta.get("thinking"))
            model = args.model or state.finetuned_model(dataset) or "gpt-4-turbo"
            memory_manager = memories.MemoryManager(
                dataset,
                {MetaDataKeyEnum.PARTICIPANTS: {"q": "someone", "a": target}},
            )
            answer = memory_manager.ask_question(args.question, model=model, thinking=thinking)
            print(f"Answer: {answer}")
    else:
        print(f"Unknown action: {args.action}")


def _has_mlx_target(extra: List[str]) -> bool:
    for i, tok in enumerate(extra):
        if tok == "--target=mlx":
            return True
        if tok == "--target" and i + 1 < len(extra) and extra[i + 1].lower() == "mlx":
            return True
    return False


def run_status(dataset, *, as_json: bool = False) -> None:
    """Display project/dataset status in human-readable or JSON form."""
    from . import hx, state

    info = state.detailed_status(dataset)
    if as_json:
        print(json.dumps(info, indent=2))
        return

    hx.banner(f"status · {info['name']}")
    hx.say(f"layout:   {info['layout']} ({info['root']})")
    hx.say(f"target:   {info['target'] or '(not set)'}")
    hx.say(f"thinking: {'yes' if info['thinking'] else 'no'}")
    corpus_span = (
        f" ({info['corpus_date_min']} .. {info['corpus_date_max']})"
        if info["corpus_date_min"]
        else ""
    )
    hx.say(
        f"corpus:   {info['corpus_docs']} doc(s){corpus_span}, "
        f"{info['chunks']} chunk(s), embedded: {'yes' if info['embedded'] else 'no'}"
    )
    tx_span = (
        f" ({info['transcript_date_min']} .. {info['transcript_date_max']})"
        if info["transcript_date_min"]
        else ""
    )
    hx.say(f"convos:   {info['transcripts']} transcript(s), {info['exchanges']} exchange(s){tx_span}")
    for ctx, count in sorted(info["contexts"].items()):
        hx.say(f"          - {ctx}: {count}")
    hx.say(
        f"finetune: generic={'yes' if info['finetune_file'] else 'no'}, "
        f"openai_jsonl={info['openai_examples']} example(s), "
        f"benchmark={'yes' if info['benchmark'] else 'no'}, "
        f"test_questions={info['questions']}"
    )
    if info["finetuned_models"]:
        hx.say("models:")
        for m in info["finetuned_models"]:
            hx.say(f"  - [{m.get('backend', '?')}] {m.get('model')} ({m.get('date', '')})")
    else:
        hx.say("models:   none trained yet")
    env = info["env"]
    hx.say(
        f"env:      llm={env['llm_model']}, reasoning={env['reasoning_model']}, "
        f"embed={env['embedding_model']}"
    )


def _expand_files(patterns: List[str]) -> List[str]:
    resolved: List[str] = []
    for raw in patterns:
        expanded = sorted(glob.glob(os.path.expanduser(raw)))
        resolved.extend(expanded or [os.path.expanduser(raw)])
    return resolved


def _extract_staged_conversations(dataset, staged_corpus_path, args: argparse.Namespace) -> int:
    """Run LLM conversation structuring on staged records without polluting grounding."""
    from . import hx, state
    from .convo_structurer import (
        existing_transcript_fingerprints,
        structure_raw_conversation,
        transcript_fingerprint,
        write_transcript,
    )

    if not staged_corpus_path.exists():
        return 0
    target = state.load_meta(dataset).get("target") or dataset.name
    seen = existing_transcript_fingerprints(dataset)
    written = 0
    for line in staged_corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        transcript = structure_raw_conversation(record["content"], target)
        resolved_date = getattr(args, "date", "") or record.get("date") or transcript.get("date") or "unknown"
        resolved_url = getattr(args, "url", "") or record.get("link") or transcript.get("url") or ""
        resolved_context = getattr(args, "context", "") or "an interview"
        fp = transcript_fingerprint(resolved_url, transcript["exchanges"])
        if fp in seen:
            hx.say(f"  skipped duplicate conversation ({record.get('title', resolved_url)})")
            continue
        seen.add(fp)
        write_transcript(
            dataset,
            transcript["participants"],
            resolved_date,
            resolved_url,
            transcript["exchanges"],
            context=resolved_context,
        )
        written += 1
    return written


def run_fetch(parser: argparse.ArgumentParser, dataset, source: str, args: argparse.Namespace) -> None:
    """
    `raft fetch <source>`: import one source into the dataset.

    lesswrong and tweets feed conversations and grounding (--role); the
    others default to grounding and also support `--role conversation`
    (structuring interviews without leaking them into grounding).
    """
    import xml.etree.ElementTree as ET

    import requests

    from . import hx, sources
    from .convo_structurer import import_conversation_file, import_text_source_file
    from .interactive import ask
    from .project import DatasetPaths

    try:
        if source == "lesswrong":
            from .lesswrong import run_lesswrong_cli, run_lesswrong_source

            if args.user:
                run_lesswrong_cli(
                    dataset,
                    args.user,
                    forum=args.forum,
                    max_conversations=200 if args.limit is None else args.limit,
                    min_karma=args.min_karma,
                    role=args.role,
                    older_comments_as_grounding=not args.no_older_comments,
                    since=args.since,
                    until=args.until,
                )
            else:
                from .state import load_meta

                run_lesswrong_source(dataset, load_meta(dataset).get("target", ""), role=args.role)
        elif source == "tweets":
            if getattr(args, "file", None):
                from .state import load_meta
                from .tweet_mode import import_scraped_tweets_file

                if dataset is None:
                    parser.error("the 'fetch tweets --file' action requires a dataset name or a Raft project (raft init)")
                paths = _expand_files(args.file)
                target = load_meta(dataset).get("target") or dataset.name
                for path in paths:
                    import_scraped_tweets_file(
                        dataset,
                        path,
                        target,
                        role=args.role,
                        since=args.since,
                        until=args.until,
                        limit=args.limit or None,
                        min_reply_chars=getattr(args, "min_reply_chars", 0),
                    )
            else:
                from .tweet_mode import run_tweet_mode

                tweet_kwargs: dict[str, Any] = {
                    "role": args.role,
                    "user": args.user,
                    "archive": args.archive,
                    "network": args.network,
                    "since": args.since,
                    "until": args.until,
                    "limit": args.limit or None,
                }
                if getattr(args, "min_reply_chars", 0) > 0:
                    tweet_kwargs["min_reply_chars"] = args.min_reply_chars
                run_tweet_mode(dataset or "", **tweet_kwargs)
        elif source == "file":
            from .flows import collect_paths
            from .state import load_meta

            paths = _expand_files(args.file) if args.file else collect_paths("Local files")
            if args.role == "conversation":
                target = load_meta(dataset).get("target") or dataset.name
                added = 0
                for path in paths:
                    written = import_conversation_file(
                        dataset,
                        path,
                        target,
                        date=args.date,
                        context=args.context,
                        url=args.url,
                        dedupe=True,
                    )
                    if written:
                        hx.ok(f"{path} -> {written}")
                        added += 1
                hx.ok(f"{added} conversation(s) imported from {len(paths)} file(s)")
            else:
                added = sum(import_text_source_file(dataset, path) for path in paths)
                hx.ok(f"{added} new document(s) from {len(paths)} file(s)")
        elif source == "substack":
            from .flows import add_substack

            if args.role == "conversation":
                with tempfile.TemporaryDirectory(prefix="raft-source-") as tmp_dir:
                    staged = DatasetPaths.legacy("source", tmp_dir)
                    add_substack(staged, args.blog, since=args.since, until=args.until, limit=args.limit or None)
                    written = _extract_staged_conversations(dataset, staged.corpus_path, args)
                hx.ok(f"{written} conversation(s) extracted from {args.blog}.substack.com")
            else:
                add_substack(dataset, args.blog, since=args.since, until=args.until, limit=args.limit or None)
        elif source == "rss":
            url = args.url or ask("Feed (or site) URL")
            if args.role == "conversation":
                with tempfile.TemporaryDirectory(prefix="raft-source-") as tmp_dir:
                    staged = DatasetPaths.legacy("source", tmp_dir)
                    sources.fetch_feed(
                        staged, url, fetch_pages=not args.no_full_pages,
                        since=args.since, until=args.until, limit=args.limit or None,
                    )
                    written = _extract_staged_conversations(dataset, staged.corpus_path, args)
                hx.ok(f"{written} conversation(s) extracted from {url}")
            else:
                added = sources.fetch_feed(
                    dataset, url, fetch_pages=not args.no_full_pages,
                    since=args.since, until=args.until, limit=args.limit or None,
                )
                hx.ok(f"{added} new document(s) from {url}")
        elif source == "url":
            url = args.url or ask("Page URL")
            if args.role == "conversation":
                with tempfile.TemporaryDirectory(prefix="raft-source-") as tmp_dir:
                    staged = DatasetPaths.legacy("source", tmp_dir)
                    sources.fetch_url(staged, url)
                    written = _extract_staged_conversations(dataset, staged.corpus_path, args)
                hx.ok(f"{written} conversation(s) extracted from {url}")
            else:
                added = sources.fetch_url(dataset, url)
                hx.ok(f"{added} new document(s) from {url}")
        elif source == "pdf":
            from .flows import collect_paths

            paths = _expand_files(args.file) if args.file else collect_paths("PDF files")
            if args.role == "conversation":
                with tempfile.TemporaryDirectory(prefix="raft-source-") as tmp_dir:
                    staged = DatasetPaths.legacy("source", tmp_dir)
                    for path in paths:
                        sources.import_pdf(staged, path)
                    written = _extract_staged_conversations(dataset, staged.corpus_path, args)
                hx.ok(f"{written} conversation(s) extracted from {len(paths)} PDF(s)")
            else:
                added = sum(sources.import_pdf(dataset, path) for path in paths)
                hx.ok(f"{added} new document(s) from {len(paths)} PDF(s)")
    except (requests.RequestException, ET.ParseError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


def _iso_day(value: str) -> str:
    """A --since / --until / --date value as YYYY-MM-DD, or "" when it is not a day."""
    from .sources import iso_date

    return iso_date(value)


def split_passthrough(argv: list, parser: argparse.ArgumentParser) -> tuple:
    """
    Separate raft's own arguments from flags meant for the finetuning
    backend (`--target mlx`, `--provider primeintellect`, `--epochs 2`).

    argparse would otherwise hand an unknown flag's value to the optional
    dataset-name positional, so inside a project `raft ft:run --target mps`
    became a dataset called "mps" with a bare --target. Anything after an
    unknown --flag belongs to that flag until the next --flag.
    """
    known = {option for action in parser._actions for option in action.option_strings}
    takes_value = {
        option for action in parser._actions for option in action.option_strings
        if action.nargs != 0 and not isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction))
    }
    ours: list = []
    theirs: list = []
    i = 0
    while i < len(argv):
        token = argv[i]
        name = token.split("=", 1)[0]
        if token.startswith("--") and name not in known:
            theirs.append(token)
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                theirs.append(argv[i])
                i += 1
            continue
        ours.append(token)
        if token in takes_value and "=" not in token and i + 1 < len(argv):
            ours.append(argv[i + 1])
            i += 1
        i += 1
    return ours, theirs


def _thinking_mode(dataset, flag: bool) -> bool:
    """--thinking sticks to the dataset, so a later --oai pass keeps the format."""
    from . import state

    if flag:
        state.update_meta(dataset, thinking=True)
        return True
    return bool(state.load_meta(dataset).get("thinking"))


if __name__ == "__main__":
    main()
