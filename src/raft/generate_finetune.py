"""
Turn the conversations (transcripts) into finetune examples, each
exchange augmented with what the persona could recall at the time: the
retrieved, first-person summaries of earlier writing and earlier
conversations -- and, for thinking models, the reasoning that leads from
that recall to the reply actually given.
"""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

from . import hx
from .convo_structurer import list_transcript_indices
from .memories import PACE, MemoryManager, MetaDataKeyEnum
from .project import DatasetLike, dataset_paths
from .sources import iso_date


def ordered_transcripts(dataset: DatasetLike) -> List[Tuple[int, Dict[str, Any]]]:
    """
    Load every numbered transcript and sort chronologically (oldest first),
    so earlier interviews/threads are remembered before later ones regardless
    of import order. Undated transcripts sort last.
    """
    paths = dataset_paths(dataset)
    loaded: List[Tuple[int, Dict[str, Any]]] = []
    for idx in list_transcript_indices(paths):
        with paths.transcript_path(idx).open(encoding="utf-8") as f:
            loaded.append((idx, json.load(f)))
    loaded.sort(key=lambda pair: (iso_date(pair[1].get("date")) or "9999-99-99", pair[0]))
    return loaded


def _process_transcript_items(
    paths: DatasetLike,
    interview_data: Dict[str, Any],
    is_benchmark: bool,
    thinking: bool = False,
    no_useful_check: bool = False,
) -> List[Dict[str, Any]]:
    """Process one transcript dict and return its [{"metadata": ...}, {"example": ...}, ...] items."""
    metadata: dict[MetaDataKeyEnum, Any] = {
        MetaDataKeyEnum(key): interview_data[key]
        for key in ["participants", "date", "url"]
    }
    memory_manager = MemoryManager(paths, metadata)

    header = {key.value: value for key, value in metadata.items()}
    if interview_data.get("context"):
        header["context"] = interview_data["context"]
    items: List[Dict[str, Any]] = [{"metadata": header}]
    prev_answer = ""

    for exchange in interview_data.get("exchanges", []):
        question, answer = exchange
        context: Dict[str, Any] = {"question": question, "answer": answer}

        if no_useful_check:
            similar_memories = memory_manager.get_similar_and_summarize(
                exchange, prev_answer, store=not is_benchmark, no_useful_check=True
            )
        else:
            similar_memories = memory_manager.get_similar_and_summarize(
                exchange, prev_answer, store=not is_benchmark
            )
        if len(similar_memories) > 0:
            context["similar_memories"] = similar_memories
        if thinking:
            context["reasoning"] = memory_manager.reasoning_trace(
                question, answer, similar_memories, prev_answer
            )

        items.append({"example": context})
        prev_answer = answer

    return items


def process_transcripts(
    dataset: DatasetLike,
    suffix: str,
    is_benchmark: bool,
    thinking: bool = False,
    no_useful_check: bool = False,
) -> List[Dict[str, Any]]:
    """
    Process one conversation transcript on disk and return its items.

    Args:
        dataset: Dataset name or project paths.
        suffix (str): The transcript index, or "benchmark".
        is_benchmark (bool): Benchmark conversations are never remembered
            as conversation memories (they would leak into training).
        thinking (bool): Also write a reasoning trace per exchange.
        no_useful_check (bool): Skip usefulness check when summarizing memories.
    """
    paths = dataset_paths(dataset)
    with paths.transcript_path(suffix).open(encoding="utf-8") as f:
        interview_data = json.load(f)
    return _process_transcript_items(
        paths,
        interview_data,
        is_benchmark,
        thinking=thinking,
        no_useful_check=no_useful_check,
    )


def _conversation_key(meta: Dict[str, Any], first_question: str) -> Tuple[str, str, str]:
    return (
        str(meta.get("url") or ""),
        str(meta.get("date") or ""),
        first_question,
    )


def _completed_keys(items: List[Dict[str, Any]]) -> set[Tuple[str, str, str]]:
    """Keys of conversations already present in a loaded generic finetune list."""
    groups: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = []
    for item in items:
        if "metadata" in item:
            groups.append((item["metadata"], []))
        elif groups and "example" in item:
            groups[-1][1].append(item["example"])
    keys: set[Tuple[str, str, str]] = set()
    for meta, examples in groups:
        first_q = str(examples[0].get("question") or "") if examples else ""
        keys.add(_conversation_key(meta, first_q))
    return keys


def generate_finetune(
    dataset: DatasetLike,
    thinking: bool = False,
    no_useful_check: bool = False,
    resume: bool = False,
) -> None:
    """
    Generate the generic finetune file from every conversation, chronologically.
    Writes atomically after each conversation so interrupted runs can `--resume`.

    Args:
        dataset: Dataset name or project paths.
        thinking (bool): Write reasoning traces for a thinking model.
        no_useful_check (bool): Skip usefulness check when summarizing memories.
        resume (bool): Keep existing completed conversations in the generic file.
    """
    paths = dataset_paths(dataset)
    MemoryManager.reset_trace_stats()

    items: List[Dict[str, Any]] = []
    done_keys: set[Tuple[str, str, str]] = set()
    if resume and paths.finetune_path.exists():
        try:
            loaded = json.loads(paths.finetune_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = loaded
                done_keys = _completed_keys(items)
                if done_keys:
                    hx.say(f"resuming: {len(done_keys)} conversation(s) already in {paths.finetune_path}")
        except json.JSONDecodeError as e:
            raise ValueError(
                f"{paths.finetune_path} is not complete JSON ({e}); cannot --resume"
            ) from e

    transcripts = ordered_transcripts(paths)
    paths.finetune_path.parent.mkdir(parents=True, exist_ok=True)
    processed = 0
    skipped = 0
    for idx, interview_data in transcripts:
        exchanges = interview_data.get("exchanges") or []
        first_q = str(exchanges[0][0]) if exchanges else ""
        key = _conversation_key(interview_data, first_q)
        if resume and key in done_keys:
            skipped += 1
            continue
        hx.step(f"conversation #{idx} ({interview_data.get('date') or 'unknown'})")
        items.extend(
            _process_transcript_items(
                paths,
                interview_data,
                is_benchmark=False,
                thinking=thinking,
                no_useful_check=no_useful_check,
            )
        )
        _write_generic(paths.finetune_path, items)
        done_keys.add(key)
        processed += 1
        if PACE:
            time.sleep(PACE)

    if not items and not transcripts:
        _write_generic(paths.finetune_path, [])

    msg = f"{processed} conversation(s) processed"
    if skipped:
        msg += f" ({skipped} resumed/skipped)"
    hx.say(msg)
    if thinking:
        hx.say(f"reasoning traces: {MemoryManager.trace_stats}")
    hx.ok(f"generic finetune file generated in: {paths.finetune_path}")


def _write_generic(path: Path, items: List[Any]) -> None:
    """Replace the generic file atomically (a temp file, then a rename)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(items, f, indent=4)
    os.replace(tmp, path)


def recheck_traces(dataset: DatasetLike, regenerate: str = "recall") -> Dict[str, int]:
    """
    Judge every reasoning trace in the generic file against its reply and
    rewrite the ones that fail, without redoing retrieval. A trace that no
    attempt could replace is kept aside as "reasoning_previous" (never
    lost) while "reasoning" is emptied to recall-only; the file is written
    after every conversation, atomically, so an interrupted run keeps its
    progress. Conversations are independent, so RAFT_WORKERS of them run
    at once (default 1).

    Args:
        regenerate: which existing traces to discard before judging --
            "none" (judge all as they are), "recall" (examples that carry
            recall, whose traces predate the rule about leaning on it only
            as far as the reply does), or "all" (a new writer, say).
    """
    if regenerate not in ("none", "recall", "all"):
        raise ValueError(f"regenerate must be none, recall or all, not {regenerate!r}")
    paths = dataset_paths(dataset)
    try:
        with paths.finetune_path.open() as f:
            items = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"{paths.finetune_path} is not complete JSON ({e}); a run may still be writing it -- "
            f"finish or rerun `{paths.command('ft:gen')}` first"
        ) from e
    MemoryManager.reset_trace_stats()

    # Group the flat file into conversations: a metadata item and its examples.
    groups: List[tuple] = []
    for item in items:
        if "metadata" in item:
            groups.append((item["metadata"], []))
        elif groups and item.get("example", {}).get("answer"):
            groups[-1][1].append(item["example"])

    write_lock = threading.Lock()
    done = {"conversations": 0, "checked": 0}

    def process(group: tuple) -> int:
        meta, examples = group
        manager = MemoryManager(paths, {MetaDataKeyEnum(k): meta[k] for k in ("participants", "date", "url") if k in meta})
        prev_answer = ""
        for example in examples:
            memories = example.get("similar_memories", "")
            previous = example.get("reasoning", "")
            discard = regenerate == "all" or (regenerate == "recall" and memories)
            hx.step(" ".join(example["question"].split())[:100])
            trace = manager.reasoning_trace(
                example["question"], example["answer"], memories, prev_answer, existing="" if discard else previous
            )
            if previous and trace != previous:
                example["reasoning_previous"] = previous
            example["reasoning"] = trace
            prev_answer = example["answer"]
        with write_lock:
            done["conversations"] += 1
            done["checked"] += len(examples)
            _write_generic(paths.finetune_path, items)
            hx.say(f"  {done['conversations']}/{len(groups)} conversation(s) re-judged")
        return len(examples)

    workers = max(1, int(os.environ.get("RAFT_WORKERS", "1")))
    if workers == 1:
        for group in groups:
            process(group)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(process, groups))
    _write_generic(paths.finetune_path, items)
    hx.ok(f"{done['checked']} reasoning trace(s) checked: {MemoryManager.trace_stats}")
    return dict(MemoryManager.trace_stats)


def generate_benchmark(
    dataset: DatasetLike,
    thinking: bool = False,
    no_useful_check: bool = False,
) -> None:
    """
    Generate benchmark data for a given dataset.

    Args:
        dataset: Dataset name or project paths.
        thinking (bool): Write reasoning traces for a thinking model.
        no_useful_check (bool): Skip usefulness check when summarizing memories.
    """
    paths = dataset_paths(dataset)
    paths.benchmark_generated_path.parent.mkdir(parents=True, exist_ok=True)
    items = process_transcripts(
        paths,
        "benchmark",
        True,
        thinking=thinking,
        no_useful_check=no_useful_check,
    )
    _write_generic(paths.benchmark_generated_path, items)
    hx.ok(f"benchmark file generated in: {paths.benchmark_generated_path}")
