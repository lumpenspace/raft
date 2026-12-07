from typing import Dict, Tuple, Any, Generator, List
import json
import os
from pathlib import Path
import tiktoken
import pandas as pd
from pandas import DataFrame

from . import hx
from .project import DatasetLike, dataset_paths

DEFAULT_CHUNK_TOKENS = 1024
DEFAULT_CHUNK_OVERLAP = 128
MAX_EMBEDDING_LENGTH = int(os.environ.get("RAFT_CHUNK_TOKENS", str(DEFAULT_CHUNK_TOKENS)))
encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")


def begin_json_file(path: str | Path) -> None:
    """
    Begin a JSON file by writing the opening bracket.

    Args:
        name (str): The name of the file (without extension).
    """
    write_to_file(path, "[\n", "w")


def end_json_file(path: str | Path) -> None:
    """
    End a JSON file by writing the closing bracket.

    Args:
        name (str): The name of the file (without extension).
    """
    write_to_file(path, "\n]", "a")


def write_to_file(path: str | Path, data: str, mode: str = "a") -> None:
    """
    Write data to a file.

    Args:
        name (str): The name of the file (without extension).
        data (str): The data to write.
        mode (str, optional): The file open mode. Defaults to "a" (append).
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open(mode) as f:
        f.write(data)


def write_context_to_file(
    filename: str | Path, context: Dict[str, Any], suffix: int, j: int
) -> None:
    """
    Write context to a file in JSON format.

    Args:
        filename (str): The name of the file to write to.
        context (Dict[str, Any]): The context data to write.
        suffix (int): The suffix number.
        j (int): The index of the context.
    """
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        if suffix > 1 or j > 0:
            f.write(",\n")
        json.dump(context, f, indent=4)


def _split_long_line(line: str, max_tokens: int) -> List[Tuple[str, int]]:
    """Split a single line into pieces of at most ``max_tokens`` tokens without truncating."""
    # Text about tokenizers contains strings like <|endoftext|>; they are
    # text here, not special tokens, and must not abort the chunking.
    encoded = encoding.encode(line, disallowed_special=())
    if len(encoded) <= max_tokens:
        return [(line, len(encoded))]
    pieces: List[Tuple[str, int]] = []
    for start in range(0, len(encoded), max_tokens):
        window = encoded[start : start + max_tokens]
        pieces.append((encoding.decode(window), len(window)))
    return pieces


def map_line(line: str) -> Tuple[str, str, int]:
    """
    Map a line to its encoded form and length.

    Args:
        line (str): The input line.

    Returns:
        Tuple[str, str, int]: The original or first-window text,
            decoded version, and length.
    """
    encoded = encoding.encode(line, disallowed_special=())
    if len(encoded) <= MAX_EMBEDDING_LENGTH:
        return (line, encoding.decode(encoded), len(encoded))
    window = encoded[:MAX_EMBEDDING_LENGTH]
    decoded = encoding.decode(window)
    return (decoded, decoded, len(window))


def split_into_chunks(
    blog_posts: DataFrame,
    max_tokens: int | None = None,
    overlap: int | None = None,
) -> Generator[Tuple[Dict[str, Any], str], None, None]:
    """
    Split corpus documents into overlapping token-bounded chunks.

    Args:
        blog_posts (DataFrame): The documents to split.
        max_tokens (int, optional): Maximum tokens per chunk (defaults to
            RAFT_CHUNK_TOKENS or DEFAULT_CHUNK_TOKENS).
        overlap (int, optional): Trailing token overlap carried between
            consecutive chunks (defaults to RAFT_CHUNK_OVERLAP or
            DEFAULT_CHUNK_OVERLAP).

    Yields:
        Tuple[Dict[str, Any], str]: Metadata and content for each chunk.
    """
    resolved_max = max(
        64,
        max_tokens
        if max_tokens is not None
        else int(os.environ.get("RAFT_CHUNK_TOKENS", str(DEFAULT_CHUNK_TOKENS))),
    )
    resolved_overlap = (
        overlap
        if overlap is not None
        else int(os.environ.get("RAFT_CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))
    )
    resolved_overlap = max(0, min(resolved_overlap, resolved_max // 2))

    for _, post in blog_posts.iterrows():
        hx.say(f"splitting {post['title']}")
        lines: List[Tuple[str, int]] = []
        for raw_line in str(post["content"]).split("\n"):
            lines.extend(_split_long_line(raw_line, resolved_max))

        chunks: List[str] = []
        chunk_lines: List[Tuple[str, int]] = []
        chunk_length = 0

        for line_text, length in lines:
            if chunk_lines and chunk_length + length > resolved_max:
                chunks.append("\n".join(text for text, _ in chunk_lines))
                # Carry trailing lines up to resolved_overlap tokens into the next chunk.
                carried: List[Tuple[str, int]] = []
                carried_tokens = 0
                if resolved_overlap > 0:
                    for prev_text, prev_len in reversed(chunk_lines):
                        if carried_tokens + prev_len > resolved_overlap:
                            break
                        if carried_tokens + prev_len + length > resolved_max:
                            break
                        carried.append((prev_text, prev_len))
                        carried_tokens += prev_len
                    carried.reverse()
                chunk_lines = carried
                chunk_length = carried_tokens
            chunk_lines.append((line_text, length))
            chunk_length += length

        if chunk_lines:
            chunks.append("\n".join(text for text, _ in chunk_lines))

        total_parts = len(chunks)
        date_val = (
            post["date"]
            if isinstance(post["date"], str)
            else post["date"].isoformat()
        )
        for part, content in enumerate(chunks, start=1):
            metadata = {
                "title": post["title"],
                "url": post["link"],
                "date": date_val,
                "total_parts": str(total_parts),
                "part": str(part),
            }
            yield metadata, content


def chunker(
    dataset: DatasetLike,
    max_tokens: int | None = None,
    overlap: int | None = None,
) -> int:
    """
    Process a corpus JSONL file and split its contents into chunks.

    Args:
        dataset: Dataset name or project paths.
        max_tokens: Optional token limit per chunk.
        overlap: Optional token overlap between adjacent chunks.

    Returns:
        int: Number of chunks written.
    """
    paths = dataset_paths(dataset)
    sourcefile = paths.corpus_path
    outputfile = paths.chunks_path
    outputfile.parent.mkdir(parents=True, exist_ok=True)

    try:
        with sourcefile.open("r") as f:
            data = [json.loads(line) for line in f if line.strip()]
    except json.JSONDecodeError as e:
        hx.fail(f"error decoding JSON in {sourcefile} at line {e.lineno}: {e}")
        raise
    except OSError as e:
        hx.fail(f"could not read {sourcefile}: {e}")
        raise

    if not data:
        hx.warn(f"no documents found in {sourcefile}")
        outputfile.write_text("", encoding="utf-8")
        return 0

    blog_posts: DataFrame = pd.DataFrame(data)
    hx.step(f"splitting {len(blog_posts)} document(s) into chunks")

    count = 0
    with outputfile.open("w") as f:
        for item in split_into_chunks(blog_posts, max_tokens=max_tokens, overlap=overlap):
            f.write(json.dumps(item) + "\n")
            count += 1
    hx.ok(f"{count} chunk(s) written to {outputfile}")
    return count
