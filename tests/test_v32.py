"""Offline test coverage for RAFT 3.2.0: CLI subparsers, pipeline fixes, MLX target, and InterviewSession."""

import json
import types
from unittest.mock import patch

import pandas as pd
import pytest

from raft import (
    __version__,
    cli,
    convo_structurer,
    embeddings_helpers,
    files_helper,
    flows,
    generate_finetune,
    hf_finetune,
    lesswrong,
    serve,
    state,
    tweet_mode,
)
from raft.memories import MemoryManager, MetaDataKeyEnum
from raft.project import initialize_project


@pytest.fixture
def project(tmp_path, monkeypatch):
    proj, _ = initialize_project(tmp_path / "nick")
    monkeypatch.chdir(proj.root)
    return proj


def _run_cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["raft", *argv])
    cli.main()


# -- 1. CLI subparsers, version, status, fetch file/url --conversation, eval --


def test_cli_version_and_scoped_subparser_help(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "--version")
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "fetch", "lesswrong", "-h")
    assert exc.value.code == 0
    lw_help = capsys.readouterr().out
    assert "--forum" in lw_help and "--min-karma" in lw_help
    assert "--archive" not in lw_help and "--blog" not in lw_help

    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, "fetch", "substack", "--url", "https://nope")
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_cli_init_target_and_status_json(tmp_path, monkeypatch, capsys):
    target_dir = tmp_path / "land"
    _run_cli(monkeypatch, "init", str(target_dir), "--target", "Nick Land")
    monkeypatch.chdir(target_dir)
    assert state.load_meta(initialize_project(target_dir)[0])["target"] == "Nick Land"

    convo_structurer.write_transcript(
        initialize_project(target_dir)[0],
        {"q": "Host", "a": "Nick Land"},
        "2018-05-01",
        "https://example.com/1",
        [["q1", "a1"], ["q2", "a2"]],
        context="an interview",
    )
    capsys.readouterr()
    _run_cli(monkeypatch, "status", "--json")
    payload = json.loads(capsys.readouterr().out)
    assert payload["target"] == "Nick Land"
    assert payload["transcripts"] == 1
    assert payload["exchanges"] == 2
    assert payload["contexts"] == {"an interview": 1}


def test_cli_fetch_file_and_url_as_conversation(project, tmp_path, monkeypatch):
    state.update_meta(project, target="Nick Land")
    raw_file = tmp_path / "interview.txt"
    raw_file.write_text("Host: Why acceleration?\nNick Land: Because capital.", encoding="utf-8")

    fake_structured = {
        "participants": {"q": "Host", "a": "Nick Land"},
        "date": None,
        "url": None,
        "exchanges": [["Why acceleration?", "Because capital."]],
    }
    with patch("raft.convo_structurer.structure_raw_conversation", return_value=fake_structured):
        _run_cli(
            monkeypatch,
            "fetch",
            "file",
            "--file",
            str(raw_file),
            "--role",
            "conversation",
            "--date",
            "2017-03-14",
            "--context",
            "a podcast interview",
        )
        # Re-importing the exact same file is deduplicated.
        _run_cli(
            monkeypatch,
            "fetch",
            "file",
            "--file",
            str(raw_file),
            "--role",
            "conversation",
            "--date",
            "2017-03-14",
            "--context",
            "a podcast interview",
        )
    assert state.dataset_status(project)["transcripts"] == 1
    tx = json.loads(project.transcript_path(1).read_text(encoding="utf-8"))
    assert tx["date"] == "2017-03-14" and tx["context"] == "a podcast interview"
    assert not project.corpus_path.exists()

    # fetch url --role conversation stages away from grounding corpus
    with patch("raft.sources._http_get", return_value="<article>Host: Q?\nLand: A.</article>"), patch(
        "raft.convo_structurer.structure_raw_conversation",
        return_value={"participants": {"q": "Host", "a": "Nick Land"}, "date": "2019-01-02", "exchanges": [["Q?", "A."]]},
    ):
        _run_cli(monkeypatch, "fetch", "url", "--url", "https://example.com/interview", "--role", "conversation")
    assert state.dataset_status(project)["transcripts"] == 2
    assert not project.corpus_path.exists()


def test_cli_eval_and_no_useful_check(project, monkeypatch):
    with patch("raft.serve.run_eval") as run_eval:
        _run_cli(monkeypatch, "eval", "--model", "ft:nick")
    assert run_eval.call_args.kwargs["model"] == "ft:nick"

    with patch("raft.generate_finetune.generate_finetune") as gen, patch(
        "raft.oai_finetune.create_openai_finetune_file"
    ):
        _run_cli(monkeypatch, "ft:gen", "--no-useful-check", "--resume")
    assert gen.call_args.kwargs["no_useful_check"] is True
    assert gen.call_args.kwargs["resume"] is True


# -- 2. Long transcript chunking, safe unknown dates, context preservation --


def test_long_raw_transcript_splits_and_dedupes_boundaries(monkeypatch):
    part1 = ("Host: Question one?\nNick: Answer one.\n\n" * 400)[:23000]
    part2 = ("Host: Question two?\nNick: Answer two.\n\n" * 400)[:23000]
    raw = part1 + "\n\n" + part2
    responses = iter(
        [
            {"participants": {"q": "Host", "a": "Nick"}, "date": "2018-04-01", "exchanges": [["Q1", "A1"], ["Q_mid", "A_mid"]]},
            {"participants": {"q": "Host", "a": "Nick"}, "date": None, "exchanges": [["Q_mid", "A_mid"], ["Q2", "A2"]]},
        ]
    )

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    payload = next(responses)
                    return types.SimpleNamespace(
                        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=json.dumps(payload)))]
                    )

    monkeypatch.setattr(convo_structurer, "helper_client", lambda: FakeClient())
    result = convo_structurer.structure_raw_conversation(raw, "Nick")
    assert result["exchanges"] == [["Q1", "A1"], ["Q_mid", "A_mid"], ["Q2", "A2"]]
    assert result["date"] == "2018-04-01"


def test_undated_import_stays_unknown_and_preserves_context(project, tmp_path):
    tx_file = tmp_path / "tx.json"
    tx_file.write_text(
        json.dumps(
            {
                "participants": {"q": "Pat", "a": "Nick"},
                "date": "",
                "url": "",
                "context": "a roundtable",
                "exchanges": [["Q", "A"]],
            }
        ),
        encoding="utf-8",
    )
    out = convo_structurer.import_conversation_file(project, str(tx_file), "Nick")
    loaded = json.loads(open(out, encoding="utf-8").read())
    assert loaded["date"] == "unknown"
    assert loaded["context"] == "a roundtable"


# -- 3. Transcript deduplication and tweet reply filter --


def test_tweet_dedupe_and_min_reply_chars(project):
    docs = [
        {
            "id": "1",
            "text": "short",
            "metadata": {"target_created_at": "2024-01-01T00:00:00Z", "target_url": "https://x.com/n/status/1"},
            "messages": [{"username": "a", "text": "hi?"}, {"username": "nick", "text": "@a lol https://t.co/x"}],
        },
        {
            "id": "2",
            "text": "long",
            "metadata": {"target_created_at": "2024-01-02T00:00:00Z", "target_url": "https://x.com/n/status/2"},
            "messages": [
                {"username": "a", "text": "why modernity?"},
                {"username": "nick", "text": "@a Positive feedback loops dissolve stable hierarchies."},
            ],
        },
    ]
    tweet_mode.import_documents(project, docs, "nick", min_reply_chars=20)
    assert state.dataset_status(project)["transcripts"] == 1
    # Re-importing same documents skips duplicates.
    tweet_mode.import_documents(project, docs, "nick", min_reply_chars=20)
    assert state.dataset_status(project)["transcripts"] == 1


def test_lesswrong_dedupes_only_identical_threads_not_same_post(project):
    groups = [
        {"date": "2024-01-01", "url": "https://lw/posts/p1", "title": "P1", "questioner": "A", "exchanges": [["q1", "a1"]]},
        {"date": "2024-01-02", "url": "https://lw/posts/p1", "title": "P1", "questioner": "B", "exchanges": [["q2", "a2"]]},
    ]
    assert lesswrong.write_transcripts(project, groups, "LessWrong", "Nick") == 2
    assert lesswrong.write_transcripts(project, groups, "LessWrong", "Nick") == 0


# -- 4. Token-safe overlapping chunker --


def test_chunker_preserves_long_lines_with_overlap_and_raises_on_bad_json(project):
    long_line = " ".join(f"word{i}" for i in range(600))  # > 512 tokens on a single line
    df = pd.DataFrame([{"title": "Essay", "link": "https://e/1", "date": "2020-01-01", "content": long_line}])
    chunks = list(files_helper.split_into_chunks(df, max_tokens=200, overlap=32))
    assert len(chunks) >= 3
    joined = " ".join(text for _, text in chunks)
    assert "word0" in joined and "word599" in joined
    assert chunks[0][0]["total_parts"] == str(len(chunks))

    project.corpus_path.parent.mkdir(parents=True, exist_ok=True)
    project.corpus_path.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        files_helper.chunker(project)


# -- 5. Batched, resumable embeddings & collision-free IDs & Q+A vectors --


def test_batched_resumable_embeddings_and_unique_ids(project, monkeypatch):
    project.chunks_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        ({"title": "Same", "url": "https://e/1", "date": "2020-01-01", "part": "1"}, "chunk one"),
        ({"title": "Same", "url": "https://e/2", "date": "2020-01-02", "part": "1"}, "chunk two"),
    ]
    project.chunks_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stored_ids = []

    class FakeCollection:
        def __init__(self):
            self.items = {}

        def get(self, include=None):
            return {"ids": list(self.items.keys()), "metadatas": [v[1] for v in self.items.values()]}

        def upsert(self, ids, embeddings, documents, metadatas):
            for cid, doc, meta in zip(ids, documents, metadatas):
                self.items[cid] = (doc, meta)
                stored_ids.append(cid)

    fake_col = FakeCollection()

    class FakeChroma:
        def get_or_create_collection(self, name):
            return fake_col

    batch_calls = []
    monkeypatch.setattr(embeddings_helpers, "PersistentClient", lambda path: FakeChroma())
    monkeypatch.setattr(
        embeddings_helpers,
        "get_embeddings_batch",
        lambda docs: (batch_calls.append(docs), [[0.1, 0.2] for _ in docs])[1],
    )

    assert embeddings_helpers.store_grounding_embeddings(project, batch_size=10) == 2
    assert len(set(stored_ids)) == 2  # same title, distinct URLs -> distinct IDs
    assert len(batch_calls) == 1
    # Second run skips already-dated chunks.
    assert embeddings_helpers.store_grounding_embeddings(project, batch_size=10) == 0


def test_exchange_memory_embeds_question_and_answer(project):
    manager = MemoryManager.__new__(MemoryManager)
    manager.dataset = project
    manager.name = "nick"
    manager.metadata = {
        MetaDataKeyEnum.DATE: "2024-05-01",
        MetaDataKeyEnum.URL: "https://x/1",
        MetaDataKeyEnum.PARTICIPANTS: {"q": "Pat", "a": "Nick"},
    }
    manager._dated = True

    class FakeCol:
        def query(self, **kwargs):
            return {"metadatas": [[]], "documents": [[]]}

    manager.collection = FakeCol()
    seen_texts = []
    with patch("raft.memories.get_embedding", side_effect=lambda t: (seen_texts.append(t), [0.1])[1]), patch(
        "raft.memories.store_exchange_embedding"
    ):
        manager.get_similar_extracts(["Question?", "Distinct answer."], store=True)
    assert seen_texts == ["Question?", "Question?\nDistinct answer."]


# -- 6. Target author name resolution --


def test_memory_manager_author_name_prefers_target(project):
    state.update_meta(project, target="Nick Land")
    with patch("raft.memories.OpenAI"):
        m1 = MemoryManager(project, {})
        m2 = MemoryManager(project, {MetaDataKeyEnum.PARTICIPANTS: {"q": "A", "a": "N. Land"}})
    assert m1.author_name == "Nick Land"
    assert m2.author_name == "N. Land"


# -- 7. Chronological, atomic, resumable ft:gen --


def test_generate_finetune_chronological_and_resumable(project):
    convo_structurer.write_transcript(project, {"q": "A", "a": "Nick"}, "2024-01-01", "u2", [["q_late", "a_late"]])
    convo_structurer.write_transcript(project, {"q": "B", "a": "Nick"}, "2018-01-01", "u1", [["q_early", "a_early"]])

    order = []

    def fake_recall(self, exchange, prev_answer, store=True, no_useful_check=False):
        order.append((exchange[0], no_useful_check))
        return ""

    with patch.object(MemoryManager, "__init__", lambda self, *a, **k: None), patch.object(
        MemoryManager, "get_similar_and_summarize", fake_recall
    ):
        generate_finetune.generate_finetune(project, no_useful_check=True)

    assert order == [("q_early", True), ("q_late", True)]

    # Resume skips completed conversations and only processes newly added transcripts.
    convo_structurer.write_transcript(project, {"q": "C", "a": "Nick"}, "2025-01-01", "u3", [["q_newest", "a_newest"]])
    order.clear()
    with patch.object(MemoryManager, "__init__", lambda self, *a, **k: None), patch.object(
        MemoryManager, "get_similar_and_summarize", fake_recall
    ):
        generate_finetune.generate_finetune(project, resume=True)
    assert order == [("q_newest", False)]


# -- 8. Native MLX training target --


def test_mlx_dataset_split_config_and_dry_run(project, monkeypatch):
    state.update_meta(project, thinking=True)
    project.finetune_openai_path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "messages": [
            {"role": "system", "content": "You are Nick Land."},
            {"role": "user", "content": "Why?", "name": "Host"},
            {"role": "assistant", "content": "<think>\nRecalling...\n\nReason.\n</think>\n\nReply.", "name": "Nick"},
        ]
    }
    project.finetune_openai_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    qwen38_tpl = "{%- if message.reasoning_content is string %}{%- set reasoning_content = message.reasoning_content %}{%- endif %}"
    with patch("raft.hf_finetune.fetch_chat_template", return_value=qwen38_tpl), patch(
        "raft.hf_finetune.load_opbdh", side_effect=AssertionError("opbdh should not load for mlx")
    ):
        res = hf_finetune.run_hf_finetune(
            project,
            "mlx-community/Qwen3.5-27B-4bit",
            ["--target", "mlx", "--epochs", "3", "--fuse", "--dry-run"],
        )
    assert res == ""
    train_row = json.loads((project.mlx_run_path / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert train_row["messages"][-1] == {
        "role": "assistant",
        "reasoning_content": "Recalling...\n\nReason.",
        "content": "Reply.",
    }
    assert "name" not in train_row["messages"][1]
    cfg = (project.mlx_run_path / "lora_config.yaml").read_text(encoding="utf-8")
    assert "mask_prompt: true" in cfg and "grad_checkpoint: true" in cfg and "iters: 3" in cfg

    # Non-dry-run records fused model metadata cleanly.
    with patch("raft.hf_finetune.fetch_chat_template", return_value=qwen38_tpl), patch(
        "raft.mlx_finetune.require_mlx_lm"
    ), patch("raft.mlx_finetune.subprocess.run") as sub:
        model_out = hf_finetune.run_hf_finetune(
            project, "mlx-community/Qwen3.5-27B-4bit", ["--target", "mlx", "--fuse"]
        )
    assert sub.call_count == 2
    assert model_out.endswith("/fused")
    assert state.model_backend(project, model_out) == "mlx"


# -- 9. Multi-turn InterviewSession, export, web, and eval --


def test_interview_session_multiturn_mlx_export_and_eval(project, tmp_path, monkeypatch):
    state.update_meta(project, target="Nick Land", thinking=True)
    state.record_finetuned_model(
        project,
        str(tmp_path / "adapters"),
        "mlx",
        base_model="mlx-community/Qwen3.5-27B-4bit",
        adapter_path=str(tmp_path / "adapters"),
    )
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    class Tok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "|".join(f"{m['role']}:{m['content']}" for m in messages) + "|assistant:"

    prompts = []
    recall_prev_answers = []

    def fake_recall(self, exchange, prev_answer, store=False):
        recall_prev_answers.append(prev_answer)
        return "from 2015-01-01: \n Time is cybernetic."

    def fake_gen(model_dir, prompt, max_tokens, temperature, adapter_path=""):
        prompts.append((model_dir, adapter_path, prompt))
        return "from 2022-02-02: \n Made up memory.\nThinking through it.\n</think>\n\nFirst answer."

    with patch.object(MemoryManager, "get_similar_and_summarize", fake_recall), patch(
        "raft.serve.preview_context", return_value=[]
    ), patch("raft.comment.tokenizer_for", return_value=Tok()), patch(
        "raft.comment.generate_mlx", side_effect=fake_gen
    ):
        session = serve.InterviewSession(project, interviewer="Alice", context="an interview")
        assert session.backend == "mlx"
        t1 = session.ask("What is acceleration?")
        assert t1["reply"] == "First answer."
        assert t1["invented"] == ["from 2022-02-02: Made up memory."]
        t2 = session.ask("Follow up?")
        assert t2["reply"] == "First answer."

    assert recall_prev_answers == ["", "First answer."]
    # Second turn replays turn 1 including its <think> block.
    assert "<think>" in prompts[1][2] and "First answer." in prompts[1][2]
    assert prompts[0][0] == "mlx-community/Qwen3.5-27B-4bit"
    assert prompts[0][1] == str(tmp_path / "adapters")

    md_path = session.save(tmp_path / "interview.md")
    json_path = session.save(tmp_path / "interview.json")
    assert "Interview with Nick Land" in md_path.read_text(encoding="utf-8")
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert exported["exchanges"] == [["What is acceleration?", "First answer."], ["Follow up?", "First answer."]]

    # phase_eval and run_eval are unblocked for MLX models.
    state.add_test_question(project, "Test Q?")
    with patch("raft.flows.confirm", side_effect=lambda p, default=True: "Run" in p), patch.object(
        MemoryManager, "get_similar_and_summarize", return_value=""
    ), patch("raft.serve.preview_context", return_value=[]), patch(
        "raft.comment.tokenizer_for", return_value=Tok()
    ), patch("raft.comment.generate_mlx", return_value="Eval think</think>\n\nEval answer."):
        flows.phase_eval(project)
        assert serve.run_eval(project) == 1
    assert state.dataset_status(project)["evaluated"] is True


# -- 10. Built-in scraped tweets list & beginner interactive wizard --


def test_scraped_tweets_file_formats_dedupe_and_cli(project, tmp_path, monkeypatch):
    state.update_meta(project, target="Nick Land")

    # CSV with one standalone tweet and one reply tweet -> auto splits into corpus + conversation.
    csv_path = tmp_path / "scraped.csv"
    csv_path.write_text(
        "date,text,in_reply_to_text,in_reply_to_screen_name,url\n"
        "2019-01-01,Standalone cybernetic aphorism,,,https://x.com/n/status/1\n"
        "2019-01-02,Acceleration is not optional.,Why acceleration?,Host,https://x.com/n/status/2\n",
        encoding="utf-8",
    )
    _run_cli(monkeypatch, "fetch", "tweets", "--file", str(csv_path))
    _run_cli(monkeypatch, "fetch", "tweets", "--file", str(csv_path))  # idempotent
    st = state.dataset_status(project)
    assert st["corpus_docs"] == 1
    assert st["transcripts"] == 1
    tx = json.loads(project.transcript_path(1).read_text(encoding="utf-8"))
    assert tx["exchanges"] == [["Why acceleration?", "Acceleration is not optional."]]
    assert tx["participants"] == {"q": "Host", "a": "Nick Land"}

    # JSON array and plain text lists work without URLs/dates and deduplicate.
    json_path = tmp_path / "tweets.json"
    json_path.write_text(json.dumps({"tweets": [{"full_text": "Fragment A", "created_at": "2020-02-02"}]}), encoding="utf-8")
    txt_path = tmp_path / "tweets.txt"
    txt_path.write_text("First standalone line\n\nSecond standalone block\n", encoding="utf-8")

    res_json = tweet_mode.import_scraped_tweets_file(project, str(json_path), "Nick Land")
    res_txt = tweet_mode.import_scraped_tweets_file(project, str(txt_path), "Nick Land")
    assert res_json["documents"] == 1 and res_txt["documents"] == 2
    assert tweet_mode.import_scraped_tweets_file(project, str(txt_path), "Nick Land")["documents"] == 0


def test_beginner_wizard_plan_sources_includes_scraped_tweets(project, tmp_path):
    txt_path = tmp_path / "list.txt"
    txt_path.write_text("Tweet one\nTweet two\n", encoding="utf-8")
    with patch("raft.flows.choose", side_effect=[flows.SCRAPED_TWEETS, 1, len(flows.SOURCE_KINDS)]):
        plan = flows.plan_sources("Nick Land")
    assert plan == [{"kind": flows.SCRAPED_TWEETS, "role": "corpus"}]
    with patch("raft.flows.collect_paths", return_value=[str(txt_path)]):
        flows.import_planned_source(project, "Nick Land", plan[0])
    assert state.dataset_status(project)["corpus_docs"] == 2
