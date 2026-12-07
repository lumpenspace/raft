"""
Turn conversation examples and text sources -- structured or not -- into
the datasets raft consumes:

- transcripts: data/{name}_transcript_{i}.json -- one conversation each
  {"participants": {"q": ..., "a": ...}, "date": ..., "url": ...,
   "context": "an interview" | "a LessWrong comment thread under ...",
   "exchanges": [[question, answer], ...]}
- grounding corpus: data/{name}.jsonl, one {"title", "link", "date",
  "content"} object per line (the input of `raft chunk`).

Unstructured files are converted with an LLM; structured ones (raft
transcripts, chat-message arrays, grounding jsonl) are recognised and
passed through.
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import hx
from .project import DatasetLike, dataset_paths
from .prompt_manager import helper_client

STRUCTURER_MODEL = os.environ.get("RAFT_LLM_MODEL", "gpt-4o")

# Keep single LLM calls comfortably inside the context window.
MAX_STRUCTURE_CHARS = 24000

STRUCTURER_SYSTEM_PROMPT = """\
You extract question/answer exchanges from a raw conversation record
(interview, chat log, podcast transcript, email thread...).

The target is the person being emulated: their utterances are answers,
everyone else's are questions. Merge consecutive utterances by the same
side. Drop utterances that are not part of a question/answer flow
(stage directions, ads, timestamps). Extract only exchanges present in the source.
Never invent questions or turn an essay into synthetic conversation.
Return an empty exchanges array when no conversation is present.

Reply with JSON only, in this exact shape:
{
  "participants": {"q": "<questioner name>", "a": "<target name>"},
  "date": "<ISO date if inferable, else null>",
  "url": "<source url if present, else null>",
  "exchanges": [["<question>", "<answer>"], ...]
}"""


def transcript_path(dataset: DatasetLike, index: int | str) -> str:
    """Return the path of transcript #index for a dataset name."""
    return str(dataset_paths(dataset).transcript_path(index))


def list_transcript_indices(dataset: DatasetLike) -> List[int]:
    """Return sorted existing 1-based numbered transcript indices."""
    indices: List[int] = []
    i = 1
    while os.path.exists(transcript_path(dataset, i)):
        indices.append(i)
        i += 1
    return indices


def next_transcript_index(dataset: DatasetLike) -> int:
    """Return the first unused transcript index for a dataset name."""
    indices = list_transcript_indices(dataset)
    return (indices[-1] + 1) if indices else 1


def transcript_fingerprint(url: str, exchanges: List[List[str]]) -> str:
    """Stable SHA-256 fingerprint of a transcript's source URL and exchanges."""
    payload = json.dumps(
        {"url": url or "", "exchanges": exchanges},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def existing_transcript_fingerprints(dataset: DatasetLike) -> set[str]:
    """Fingerprints of all numbered transcripts currently stored in the dataset."""
    seen: set[str] = set()
    for idx in list_transcript_indices(dataset):
        path = Path(transcript_path(dataset, idx))
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("exchanges"), list):
            seen.add(transcript_fingerprint(str(data.get("url") or ""), data["exchanges"]))
    return seen


def write_transcript(
    dataset: DatasetLike,
    participants: Dict[str, str],
    date: str,
    url: str,
    exchanges: List[List[str]],
    index: Optional[int] = None,
    context: str = "",
) -> str:
    """
    Write one conversation as a transcript file, the unit generate_finetune
    works on: its date bounds what the persona may recall (only earlier
    writing and earlier conversations), and its context ("an interview",
    "a LessWrong comment thread under ...") frames the system prompt.

    Returns:
        str: The path written.
    """
    if index is None:
        index = next_transcript_index(dataset)
    path = transcript_path(dataset, index)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    record: Dict[str, Any] = {
        "participants": participants,
        "date": date,
        "url": url,
        "exchanges": exchanges,
    }
    if context:
        record["context"] = context
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def is_transcript(data: Any) -> bool:
    """Check whether parsed JSON already matches the transcript schema."""
    return (
        isinstance(data, dict)
        and isinstance(data.get("exchanges"), list)
        and isinstance(data.get("participants"), dict)
        and {"q", "a"} <= set(data["participants"])
    )


def parse_json_or_jsonl(raw: str) -> Any:
    """
    Parse a string as JSON, falling back to JSONL (returning the list of
    parsed lines). Returns None if it is neither.
    """
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    try:
        parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except json.JSONDecodeError:
        return None
    return parsed or None


def is_message_array(value: Any) -> bool:
    """Check whether a value looks like a chat-message array."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(m, dict) for m in value)
        and any("role" in m for m in value)
    )


def find_message_arrays(data: Any) -> List[List[Dict[str, Any]]]:
    """
    Collect every chat-message array in a parsed conversation file.

    Handles a bare message array, {"messages": [...]}, ariadne's
    {"conversations": [{"messages": [...]}, ...]}, and JSONL files whose
    lines are any of the above.

    Returns:
        List[List[Dict[str, Any]]]: One entry per conversation found.
    """
    if is_message_array(data):
        return [data]
    if isinstance(data, dict):
        if is_message_array(data.get("messages")):
            return [data["messages"]]
        if isinstance(data.get("conversations"), list):
            found = []
            for convo in data["conversations"]:
                found.extend(find_message_arrays(convo))
            return found
        return []
    if isinstance(data, list):
        found = []
        for item in data:
            found.extend(find_message_arrays(item))
        return found
    return []


def messages_to_exchanges(
    messages: List[Dict[str, Any]], target: str
) -> Tuple[List[List[str]], str]:
    """
    Convert a chat-message array (role/content, optionally name) into
    [question, answer] exchanges, treating the target's (or assistant's)
    turns as answers.

    Returns:
        Tuple[List[List[str]], str]: The exchanges and the most frequent
        questioner name found (empty string if none).
    """

    def is_answer(msg: Dict[str, Any]) -> bool:
        if target and msg.get("name", "").lower() == target.lower():
            return True
        return msg.get("role") == "assistant"

    exchanges: List[List[str]] = []
    q_names: Dict[str, int] = {}
    pending_q: List[str] = []
    for msg in messages:
        content = str(msg.get("content", "")).strip()
        if not content or msg.get("role") == "system":
            continue
        if is_answer(msg):
            if pending_q:
                exchanges.append(["\n".join(pending_q), content])
                pending_q = []
            elif exchanges:
                exchanges[-1][1] += f"\n{content}"
        else:
            pending_q.append(content)
            q_name = msg.get("name", "")
            if q_name:
                q_names[q_name] = q_names.get(q_name, 0) + 1

    questioner = max(q_names, key=lambda k: q_names[k]) if q_names else ""
    return exchanges, questioner


def _split_for_structuring(
    raw_text: str, max_chars: int = MAX_STRUCTURE_CHARS, overlap: int = 1500
) -> List[str]:
    """Split long raw transcripts on paragraph, line, or whitespace boundaries with overlap."""
    if len(raw_text) <= max_chars:
        return [raw_text]
    overlap = max(0, min(overlap, max_chars // 4))
    parts: List[str] = []
    start = 0
    total = len(raw_text)
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            # Prefer a clean break in the second half of the window.
            floor = start + max_chars // 2
            split_at = -1
            for sep in ("\n\n", "\n", " "):
                pos = raw_text.rfind(sep, floor, end)
                if pos > floor:
                    split_at = pos + len(sep)
                    break
            if split_at != -1:
                end = split_at
        parts.append(raw_text[start:end])
        if end >= total:
            break
        next_start = max(start + 1, end - overlap)
        # Advance to the start of the next line/word if we landed mid-token when overlapping.
        if next_start > start:
            nl = raw_text.find("\n", next_start, end)
            if nl != -1 and nl + 1 < end:
                next_start = nl + 1
        start = next_start
    return parts


def structure_raw_conversation(raw_text: str, target: str) -> Dict[str, Any]:
    """
    Use an LLM to turn an unstructured conversation into transcript JSON.

    Long transcripts are split on clean boundaries with overlap and merged
    with boundary deduplication.

    Args:
        raw_text (str): The raw conversation text.
        target (str): Name of the person being emulated.

    Returns:
        Dict[str, Any]: participants/date/url/exchanges dict.
    """
    client = helper_client()
    model = os.environ.get("RAFT_LLM_MODEL", STRUCTURER_MODEL)
    parts = _split_for_structuring(raw_text)
    merged_exchanges: List[List[str]] = []
    questioner = ""
    found_date = ""
    found_url = ""

    for i, part in enumerate(parts, start=1):
        if len(parts) > 1:
            hx.say(f"  structuring part {i}/{len(parts)} ({len(part)} chars)")
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": STRUCTURER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"The target is: {target}\n\n---\n\n{part}",
                },
            ],
        )
        data = json.loads(response.choices[0].message.content or "{}")
        if not found_date and data.get("date"):
            found_date = str(data["date"])
        if not found_url and data.get("url"):
            found_url = str(data["url"])
        part_q = ((data.get("participants") or {}).get("q") or "").strip()
        if part_q and (not questioner or (questioner == "Interviewer" and part_q != "Interviewer")):
            questioner = part_q
        exchanges = data.get("exchanges")
        if not isinstance(exchanges, list):
            continue
        recent = {(q.strip(), a.strip()) for q, a in merged_exchanges[-4:]}
        for pair in exchanges:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            q_text, a_text = str(pair[0]).strip(), str(pair[1]).strip()
            if not q_text or not a_text:
                continue
            if (q_text, a_text) in recent:
                continue
            merged_exchanges.append([q_text, a_text])
            recent = {(q.strip(), a.strip()) for q, a in merged_exchanges[-4:]}

    if not merged_exchanges:
        raise ValueError("the LLM could not extract any exchanges")

    return {
        "participants": {"q": questioner or "Interviewer", "a": target},
        "date": found_date or None,
        "url": found_url or None,
        "exchanges": merged_exchanges,
    }


def import_conversation_file(
    dataset: DatasetLike,
    path: str,
    target: str,
    *,
    date: str = "",
    context: str = "",
    url: str = "",
    dedupe: bool = False,
) -> str:
    """
    Import one conversation file (structured or not) as a transcript.

    Recognises: raft transcript JSON, chat-message arrays (bare list or
    {"messages": [...]} / {"conversations": [...]}), anything else is
    treated as raw text and structured with an LLM.

    Returns:
        str: The transcript path written, or "" when skipped as a duplicate.
    """
    source_path = Path(path).expanduser().resolve()
    with source_path.open() as f:
        raw = f.read()

    data = parse_json_or_jsonl(raw) if source_path.suffix in (".json", ".jsonl") else None
    seen = existing_transcript_fingerprints(dataset) if dedupe else set()

    def _maybe_write(
        participants: Dict[str, str],
        resolved_date: str,
        resolved_url: str,
        exchanges: List[List[str]],
        resolved_context: str = "",
    ) -> str:
        if dedupe and transcript_fingerprint(resolved_url, exchanges) in seen:
            hx.say(f"  skipped duplicate conversation from {source_path.name}")
            return ""
        return write_transcript(
            dataset,
            participants,
            resolved_date or "unknown",
            resolved_url,
            exchanges,
            context=resolved_context,
        )

    if is_transcript(data):
        return _maybe_write(
            data["participants"],
            date or data.get("date") or "unknown",
            url or data.get("url") or str(source_path),
            data["exchanges"],
            context or str(data.get("context") or ""),
        )

    conversations = find_message_arrays(data)
    if conversations:
        exchanges: List[List[str]] = []
        questioners: Dict[str, int] = {}
        for messages in conversations:
            got, questioner = messages_to_exchanges(messages, target)
            exchanges.extend(got)
            if questioner:
                questioners[questioner] = questioners.get(questioner, 0) + 1
        if not exchanges:
            raise ValueError(f"{path}: no question/answer exchanges found")
        top = max(questioners, key=lambda k: questioners[k]) if questioners else ""
        meta = data if isinstance(data, dict) else {}
        return _maybe_write(
            {"q": top or "Interviewer", "a": target},
            date or meta.get("date") or "unknown",
            url or meta.get("url") or str(source_path),
            exchanges,
            context or str(meta.get("context") or ""),
        )

    model = os.environ.get("RAFT_LLM_MODEL", STRUCTURER_MODEL)
    hx.step(f"{path}: unstructured, extracting exchanges with {model}")
    structured = structure_raw_conversation(raw, target)
    return _maybe_write(
        structured["participants"],
        date or structured.get("date") or "unknown",
        url or structured.get("url") or str(source_path),
        structured["exchanges"],
        context or "an interview",
    )


def import_text_source_file(dataset: DatasetLike, path: str) -> int:
    """
    Append a text source (structured grounding jsonl or raw text) to the
    grounding corpus data/{name}.jsonl.

    Returns:
        int: Number of documents appended (already-imported links are
        skipped, so re-adding a file only imports what is new).
    """
    from .sources import append_corpus_records

    source_path = Path(path).expanduser().resolve()
    with source_path.open() as f:
        raw = f.read()

    records: List[Dict[str, Any]] = []
    if source_path.suffix == ".jsonl":
        try:
            parsed = [json.loads(line) for line in raw.splitlines() if line.strip()]
            if all(isinstance(p, dict) and "content" in p for p in parsed):
                records = parsed
        except json.JSONDecodeError:
            records = []

    if not records:
        mtime = datetime.fromtimestamp(source_path.stat().st_mtime, timezone.utc)
        title = re.sub(r"[_-]+", " ", source_path.stem)
        records = [
            {
                "title": title,
                "link": str(source_path),
                "date": mtime.date().isoformat(),
                "content": raw,
            }
        ]

    return append_corpus_records(dataset, records)
