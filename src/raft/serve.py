"""
`raft serve` / phase 5: multi-turn interview & serving for the finetuned persona.

Supports:
- In-process MLX models / adapters (`--target mlx` or `RAFT_MLX_MODEL`)
- OpenAI-compatible `/v1/completions` endpoints with prefilled `<think>` recall
  (when `OPENAI_BASE_URL` + `RAFT_MLX_MODEL` tokenizer are set for thinking models)
- OpenAI finetunes and `/v1/chat/completions` endpoints

Maintains full multi-turn conversation history (including prior `<think>`
blocks for thinking models and `prev_answer` for retrieval), flags invented
`from YYYY-MM-DD:` recall lines, exports Markdown/JSON interview transcripts
(`--save`), and serves an interactive web interview UI (`--web <port>`).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from . import comment, hx, state
from .interactive import ask, bail
from .memories import MemoryManager, MetaDataKeyEnum, preview_context
from .project import DatasetLike, dataset_paths
from .prompt_manager import PromptManager

HF_SERVE_RECIPE = """\
That model is a local LoRA adapter. Serve it behind any OpenAI-compatible
endpoint and point raft at it -- on a Mac, merge and convert for mlx-lm:

  python - <<'EOF'
  from peft import AutoPeftModelForCausalLM
  from transformers import AutoTokenizer
  model = AutoPeftModelForCausalLM.from_pretrained("{adapter}")
  model.merge_and_unload().save_pretrained("merged")
  AutoTokenizer.from_pretrained("{adapter}").save_pretrained("merged")
  EOF
  mlx_lm.convert --hf-path merged --mlx-path persona-mlx -q
  mlx_lm.server --model persona-mlx --port 8080

  OPENAI_BASE_URL=http://localhost:8080/v1 OPENAI_API_KEY=x raft serve --model persona-mlx

(vLLM or llama-server work the same way.) Retrieval context for each
question is what `raft serve` shows above the answers -- the same preview
is available programmatically via raft.memories.preview_context."""


def is_local_adapter(dataset: DatasetLike, model: str) -> bool:
    """
    Whether a model is an unserved local PyTorch/HF LoRA adapter rather than
    a hosted id or an in-process MLX model.

    The backend recorded at training time is authoritative; the path
    heuristic only covers models the user typed in by hand.
    """
    paths = dataset_paths(dataset)
    backend = state.model_backend(paths, model)
    if backend == "mlx":
        return False
    if backend:
        return backend == "hf"
    candidate = Path(model).expanduser()
    if paths.project and not candidate.is_absolute():
        candidate = paths.root / candidate
    return candidate.exists() or (
        "/" in model and not model.startswith("ft:")
    )


def is_servable_model(dataset: DatasetLike, model: str) -> bool:
    """Whether raft can run inference on ``model`` right now."""
    return (
        not is_local_adapter(dataset, model)
        or bool(os.environ.get("OPENAI_BASE_URL"))
        or bool(os.environ.get("RAFT_MLX_MODEL"))
    )


def show_context(dataset: DatasetLike, question: str) -> None:
    """Print the retrieval preview for a question (chrome, stderr)."""
    rows = preview_context(dataset, question)
    if not rows:
        hx.say("(nothing embedded yet -- no retrieval context)")
        return
    hx.say("in context:")
    for row in rows:
        date = f" ({row['date']})" if row["date"] else ""
        hx.say(f"  - {row['title']}{date}: {row['snippet']}")


class InterviewSession:
    """
    Stateful multi-turn interview session with retrieval-augmented recall,
    prefilled ``<think>`` inference (MLX or ``/v1/completions``), invented-recall
    detection, and Markdown/JSON transcript export.
    """

    def __init__(
        self,
        dataset: DatasetLike,
        model: str = "",
        *,
        interviewer: str = "Interviewer",
        context: str = "an interview",
        date: str = "",
        thinking: bool | None = None,
        temperature: float = 0.7,
        max_tokens: int = comment.MAX_TOKENS,
        backend: str = "auto",
    ):
        self.paths = dataset_paths(dataset)
        self.dataset = self.paths
        meta = state.load_meta(self.paths)
        self.target: str = str(meta.get("target") or self.paths.name)
        self.interviewer = interviewer or "Interviewer"
        self.context = context or "an interview"
        self.date = date or datetime.now().date().isoformat()
        self.thinking = bool(meta.get("thinking")) if thinking is None else bool(thinking)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.turns: List[Dict[str, Any]] = []
        self.prompt_manager = PromptManager()
        self.manager = MemoryManager(
            self.paths,
            {
                MetaDataKeyEnum.DATE: self.date,
                MetaDataKeyEnum.PARTICIPANTS: {"q": self.interviewer, "a": self.target},
            },
        )
        self.model, self.adapter_path, self.backend = self._resolve_backend(model, backend)

    def _resolve_backend(self, model: str, backend: str) -> tuple[str, str, str]:
        recorded_backend = state.model_backend(self.paths, model) if model else ""
        env_mlx = os.environ.get("RAFT_MLX_MODEL", "").strip()
        if backend == "mlx":
            mlx_model, adapter = comment.resolve_mlx_model(self.paths, model)
            return mlx_model or model, adapter, "mlx"
        if backend == "completions":
            return model or env_mlx, "", "completions"
        if backend == "chat":
            return model, "", "chat"

        if recorded_backend == "mlx" or (not model and env_mlx):
            mlx_model, adapter = comment.resolve_mlx_model(self.paths, model)
            if mlx_model:
                if (
                    not adapter
                    and os.environ.get("OPENAI_BASE_URL")
                    and not Path(mlx_model).expanduser().is_dir()
                ):
                    return mlx_model, "", ("completions" if self.thinking else "chat")
                return mlx_model, adapter, "mlx"

        if not model:
            recorded_mlx, adapter = comment.resolve_mlx_model(self.paths)
            if recorded_mlx and state.model_backend(self.paths) == "mlx":
                return recorded_mlx, adapter, "mlx"

        if (
            model
            and Path(model).expanduser().is_dir()
            and not os.environ.get("OPENAI_BASE_URL")
        ):
            return model, "", "mlx"

        if os.environ.get("OPENAI_BASE_URL") and self.thinking and env_mlx:
            return model, "", "completions"

        return model, "", "chat"

    def reset(self) -> None:
        """Clear prior conversation turns while keeping the session settings."""
        self.turns.clear()

    def build_messages(
        self,
        question: str,
        memories: str = "",
        *,
        include_recall_in_system: bool = False,
    ) -> List[Dict[str, str]]:
        """
        Build chat messages matching RAFT's training layout, including prior turns
        (with their ``<think>`` blocks when ``self.thinking`` is enabled).
        """
        system = dict(
            self.prompt_manager.get_interview_system_message(
                self.interviewer,
                self.target,
                self.date,
                context=self.context,
                thinking=self.thinking,
            )
        )
        messages: List[Dict[str, str]] = [system]
        if memories and include_recall_in_system and self.thinking:
            messages[0] = {
                "role": "system",
                "content": (
                    f"{system['content']}\n\n"
                    f"What you have written before that may bear on this:\n{memories}"
                ),
            }

        for turn in self.turns:
            messages.append({"role": "user", "content": turn["question"]})
            prior_reply = turn["reply"]
            if self.thinking and turn.get("thinking"):
                prior_reply = f"<think>\n{turn['thinking']}\n</think>\n\n{prior_reply}"
            messages.append({"role": "assistant", "content": prior_reply})

        if memories and not self.thinking:
            messages.append(
                {
                    "role": "system",
                    "content": f"Earlier writing of yours that may bear on this:\n{memories}",
                }
            )
        messages.append({"role": "user", "content": question})
        return messages

    def ask(self, question: str) -> Dict[str, Any]:
        """Run one turn: retrieve memories, generate reply, detect invented recall."""
        started = time.time()
        prev_answer = self.turns[-1]["reply"] if self.turns else ""
        sources = preview_context(self.paths, question)
        memories = self.manager.get_similar_and_summarize(
            [question, ""], prev_answer, store=False
        )
        recalled = time.time()

        if self.backend == "mlx":
            messages = self.build_messages(question, memories, include_recall_in_system=False)
            prompt = comment.render_prompt(
                comment.tokenizer_for(self.model), messages, memories, self.thinking
            )
            if self.adapter_path:
                raw = comment.generate_mlx(
                    self.model,
                    prompt,
                    self.max_tokens,
                    self.temperature,
                    adapter_path=self.adapter_path,
                )
            else:
                raw = comment.generate_mlx(
                    self.model, prompt, self.max_tokens, self.temperature
                )
            opening = comment.recall_text(memories)
            out = comment.split_output(
                (f"<think>\n{opening}\n\n{raw}") if self.thinking else raw,
                prefilled=len(comment.RECALL_LINE.findall(opening)) if self.thinking else 0,
            )
        elif self.backend == "completions":
            messages = self.build_messages(question, memories, include_recall_in_system=False)
            tok_source = os.environ.get("RAFT_MLX_MODEL") or self.model
            prompt = comment.render_prompt(
                comment.tokenizer_for(tok_source), messages, memories, self.thinking
            )
            raw = comment.generate_completions(
                self.model, prompt, self.max_tokens, self.temperature
            )
            opening = comment.recall_text(memories)
            out = comment.split_output(
                (f"<think>\n{opening}\n\n{raw}") if self.thinking else raw,
                prefilled=len(comment.RECALL_LINE.findall(opening)) if self.thinking else 0,
            )
        else:
            messages = self.build_messages(question, memories, include_recall_in_system=True)
            response = self.manager.openai_client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            msg = response.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None) or ""
            if reasoning and "</think>" not in content:
                out = comment.split_output(
                    f"<think>\n{reasoning}\n</think>\n\n{content}", prefilled=0
                )
            else:
                out = comment.split_output(content, prefilled=0)
            # In chat mode, recall lives in the system prompt rather than a
            # prefilled prefix; only flag recall dates absent from retrieved memories.
            known_dates = set(re.findall(r"from (\d{4}-\d{2}-\d{2}):", memories or ""))
            out["invented"] = [
                line
                for line in out["invented"]
                if not any(f"from {d}:" in line for d in known_dates)
            ]

        turn = {
            "question": question,
            "recall": (memories or "").strip(),
            "thinking": out["thinking"],
            "invented": out["invented"],
            "reply": out["reply"],
            "sources": sources,
            "seconds": {
                "recall": round(recalled - started, 1),
                "generate": round(time.time() - recalled, 1),
            },
        }
        self.turns.append(turn)
        return turn

    def export_markdown(self) -> str:
        """Render the interview as a readable Markdown transcript."""
        lines = [
            f"# Interview with {self.target}",
            "",
            f"- **Interviewer:** {self.interviewer}",
            f"- **Date:** {self.date}",
            f"- **Setting:** {self.context}",
            f"- **Model:** {self.model}",
            "",
        ]
        for idx, turn in enumerate(self.turns, start=1):
            lines.append(f"## Turn {idx}")
            lines.append("")
            lines.append(f"**{self.interviewer}:** {turn['question']}")
            lines.append("")
            if turn.get("recall") or turn.get("thinking"):
                lines.append("<details>")
                lines.append("<summary>Recall &amp; Thinking</summary>")
                lines.append("")
                if turn.get("recall"):
                    lines.append("**Recall:**")
                    lines.append("```text")
                    lines.append(turn["recall"])
                    lines.append("```")
                if turn.get("thinking"):
                    lines.append("**Thinking:**")
                    lines.append("```text")
                    lines.append(turn["thinking"])
                    lines.append("```")
                lines.append("</details>")
                lines.append("")
            if turn.get("invented"):
                lines.append(
                    "> **Warning (unverified recall):** "
                    + " · ".join(turn["invented"])
                )
                lines.append("")
            lines.append(f"**{self.target}:** {turn['reply']}")
            lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def export_json(self) -> Dict[str, Any]:
        """Render the interview as a RAFT-compatible JSON transcript with trace metadata."""
        return {
            "participants": {"q": self.interviewer, "a": self.target},
            "date": self.date,
            "url": "",
            "context": self.context,
            "model": self.model,
            "exchanges": [[t["question"], t["reply"]] for t in self.turns],
            "turns": list(self.turns),
        }

    def save(self, path: str | Path) -> Path:
        """Write the interview transcript to ``path`` (JSON for ``.json``, else Markdown)."""
        out = Path(path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            out.write_text(
                json.dumps(self.export_json(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        else:
            out.write_text(self.export_markdown(), encoding="utf-8")
        return out


# -- Web interview UI --------------------------------------------------------

INTERVIEW_PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{target} · interview · raft</title>
<style>
  :root {{ --bg:#0f1117; --fg:#e6e6e6; --dim:#8a8f98; --mint:#67dfc2; --chrome:#4d7cff; --card:#161a23; --border:#262b36; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system, system-ui, sans-serif; }}
  main {{ max-width: 880px; margin: 0 auto; padding: 28px 16px 64px; }}
  header {{ display:flex; flex-wrap:wrap; align-items:baseline; justify-content:space-between; gap:12px; margin-bottom:16px; }}
  h1 {{ font-weight:600; font-size:20px; margin:0; }} h1 span {{ color:var(--mint); }} h1 small {{ color:var(--chrome); font-weight:400; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:16px; align-items:center; }}
  .controls input {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:7px 10px; font:13px/1.3 inherit; }}
  .btn {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:7px 12px; font:13px/1.3 inherit; cursor:pointer; text-decoration:none; }}
  .btn:hover {{ border-color:var(--mint); }}
  #thread {{ display:grid; gap:14px; margin-bottom:20px; }}
  .turn {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .q {{ color:var(--mint); font-weight:600; margin-bottom:8px; white-space:pre-wrap; }}
  .a {{ white-space:pre-wrap; }}
  details {{ margin:8px 0 10px; color:var(--dim); font-size:13px; }}
  summary {{ cursor:pointer; color:var(--chrome); }}
  pre {{ white-space:pre-wrap; background:#0b0d12; padding:10px; border-radius:6px; margin:6px 0; overflow-x:auto; }}
  .invented {{ color:#f2b36b; font-size:13px; margin-top:6px; }}
  .meta {{ color:var(--dim); font-size:12px; margin-top:8px; }}
  form {{ display:grid; gap:10px; }}
  textarea {{ width:100%; min-height:84px; resize:vertical; background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font:inherit; }}
  button[type=submit] {{ justify-self:start; background:var(--mint); color:#0b1a16; border:0; border-radius:8px; padding:10px 18px; font:inherit; font-weight:600; cursor:pointer; }}
  button[disabled] {{ opacity:.5; cursor:wait; }}
  #status {{ color:var(--mint); min-height:1.4em; font-size:13px; }}
</style>
<main>
  <header>
    <h1><span>≋</span> {target} <small>· ⟡ interview · {model}</small></h1>
    <div>
      <a class="btn" href="/export.md" download>Export .md</a>
      <a class="btn" href="/export.json" download>Export .json</a>
      <button class="btn" id="reset" type="button">Reset</button>
    </div>
  </header>
  <div class="controls">
    <input id="interviewer" value="{interviewer}" placeholder="Interviewer">
    <input id="context" value="{context}" placeholder="Setting (e.g. an interview)" style="flex:1; min-width:220px;">
  </div>
  <div id="thread"></div>
  <form id="f">
    <textarea id="q" placeholder="Ask {target} a question…"></textarea>
    <button id="go" type="submit">Ask {target}</button>
    <div id="status"></div>
  </form>
</main>
<script>
const thread = document.getElementById('thread'), q = document.getElementById('q'),
      go = document.getElementById('go'), st = document.getElementById('status');
function esc(s) {{ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;'); }}
function renderTurns(turns) {{
  const who = document.getElementById('interviewer').value || 'Interviewer';
  thread.innerHTML = turns.map(t => `
    <div class="turn">
      <div class="q">${{esc(who)}}: ${{esc(t.question)}}</div>
      ${{(t.recall || t.thinking) ? `<details><summary>Recall &amp; thinking</summary>
        ${{t.recall ? `<div><strong>Recall</strong><pre>${{esc(t.recall)}}</pre></div>` : ''}}
        ${{t.thinking ? `<div><strong>Thinking</strong><pre>${{esc(t.thinking)}}</pre></div>` : ''}}
      </details>` : ''}}
      ${{(t.invented && t.invented.length) ? `<div class="invented">Unverified recall while thinking: ${{t.invented.map(esc).join(' · ')}}</div>` : ''}}
      <div class="a">${{esc(t.reply)}}</div>
      <div class="meta">recall ${{t.seconds.recall}}s · generation ${{t.seconds.generate}}s</div>
    </div>`).join('');
}}
document.getElementById('f').onsubmit = async (e) => {{
  e.preventDefault();
  const question = q.value.trim();
  if (!question) return;
  go.disabled = true; st.textContent = 'recalling, then thinking…';
  try {{
    const r = await fetch('/ask', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        question,
        interviewer: document.getElementById('interviewer').value.trim(),
        context: document.getElementById('context').value.trim(),
      }})
    }});
    const d = await r.json();
    if (d.error) throw new Error(d.error);
    q.value = '';
    renderTurns(d.turns);
    st.textContent = '';
  }} catch (err) {{ st.textContent = 'error: ' + err.message; }}
  go.disabled = false;
}};
document.getElementById('reset').onclick = async () => {{
  await fetch('/reset', {{method: 'POST'}});
  renderTurns([]);
  st.textContent = 'conversation reset';
}};
</script>
"""


def serve_web(
    session: InterviewSession,
    port: int,
    host: str = "0.0.0.0",
    save: str = "",
) -> None:
    """Serve a multi-turn interview web UI backed by ``session``."""
    import html

    page = INTERVIEW_PAGE.format(
        target=html.escape(session.target),
        model=html.escape(session.model or "persona"),
        interviewer=html.escape(session.interviewer),
        context=html.escape(session.context),
    ).encode("utf-8")
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: N802
            hx.say(fmt % args)

        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/export.md":
                with lock:
                    body = session.export_markdown().encode("utf-8")
                return self._send(200, body, "text/markdown; charset=utf-8")
            if self.path == "/export.json":
                with lock:
                    body = json.dumps(session.export_json(), indent=2, ensure_ascii=False).encode("utf-8")
                return self._send(200, body, "application/json; charset=utf-8")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            if self.path == "/reset":
                with lock:
                    session.reset()
                return self._send(200, b'{"ok":true}', "application/json")
            if self.path != "/ask":
                return self._send(404, b"not found", "text/plain")
            try:
                payload = json.loads(raw or b"{}")
                question = str(payload.get("question") or "").strip()
                if not question:
                    raise ValueError("question cannot be empty")
                with lock:
                    if payload.get("interviewer"):
                        session.interviewer = str(payload["interviewer"])
                    if payload.get("context"):
                        session.context = str(payload["context"])
                    turn = session.ask(question)
                    if save:
                        session.save(save)
                    resp = {"turn": turn, "turns": list(session.turns)}
                self._send(200, json.dumps(resp).encode("utf-8"), "application/json")
            except Exception as e:  # noqa: BLE001
                hx.warn(f"interview turn failed: {e}")
                self._send(200, json.dumps({"error": str(e)}).encode("utf-8"), "application/json")

    hx.banner(f"interview {session.target}")
    hx.say(f"serving on http://{host}:{port}/ -- Ctrl-C stops")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def _resolve_serve_model(paths, model: str) -> str:
    if model:
        return model
    recorded = state.finetuned_model(paths)
    if recorded:
        return recorded
    env_mlx = os.environ.get("RAFT_MLX_MODEL", "").strip()
    if env_mlx:
        return env_mlx
    return ask("Model to serve (an ft:... id or MLX path; empty to abort)", "")


def run_eval(dataset: DatasetLike, model: str = "") -> int:
    """Run all stored test questions against the persona model. Returns count run."""
    paths = dataset_paths(dataset)
    model = model or state.finetuned_model(paths) or os.environ.get("RAFT_MLX_MODEL", "").strip()
    if not model:
        hx.warn(f"no finetuned model recorded for {paths.name} -- run `raft ft:run` first")
        return 0
    if not is_servable_model(paths, model):
        hx.warn(
            "the finetuned model is a local HF adapter; serve it behind an "
            "OpenAI-compatible endpoint (or train with --target mlx)"
        )
        return 0
    questions = state.test_questions(paths)
    if not questions:
        hx.warn("no test questions to run")
        return 0

    session = InterviewSession(paths, model=model)
    for question in questions:
        hx.step(question)
        show_context(paths, question)
        session.reset()
        turn = session.ask(question)
        if turn["thinking"]:
            hx.say(f"thinking: {' '.join(turn['thinking'].split())[:1500]}")
        for line in turn["invented"]:
            hx.warn(f"invented while thinking: {line}")
        print(f"\nQ: {question}\nA: {turn['reply']}\n")
    state.update_meta(
        paths, evaluated_at=datetime.now(timezone.utc).date().isoformat()
    )
    return len(questions)


def run_serve(
    dataset: DatasetLike,
    model: str = "",
    standalone: bool = True,
    *,
    interviewer: str = "Interviewer",
    context: str = "an interview",
    save: str = "",
    web: int = 0,
    temperature: float = 0.7,
    max_tokens: int = comment.MAX_TOKENS,
) -> None:
    """
    Interview / chat with the finetuned persona, retrieval-augmented.

    Args:
        dataset: Dataset name or project paths.
        model (str): Model to serve; defaults to the last finetuned
            model recorded for the dataset (or ``RAFT_MLX_MODEL``).
        standalone (bool): Print the banner (False inside ``raft interactive``).
    """
    paths = dataset_paths(dataset)
    if standalone:
        hx.banner(f"talk to {paths.name}")

    model = _resolve_serve_model(paths, model)
    if not model:
        bail(
            f"no finetuned model recorded for {paths.name} -- "
            "run `raft interactive`"
        )

    if not is_servable_model(paths, model):
        hx.say(HF_SERVE_RECIPE.format(adapter=model))
        return

    session = InterviewSession(
        paths,
        model=model,
        interviewer=interviewer,
        context=context,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if web:
        serve_web(session, web, save=save)
        return

    hx.say(
        f"interviewing {session.target} ({session.model}, {session.backend}); "
        "commands: /reset, /save <path>, /history, /quit (or empty line)"
    )

    while True:
        question = ask(f"To {session.target}", "").strip()
        if not question or question in ("/quit", "/exit"):
            if save and session.turns:
                saved = session.save(save)
                hx.ok(f"saved interview to {saved}")
            return
        if question == "/reset":
            session.reset()
            hx.say("conversation reset")
            continue
        if question == "/history":
            hx.say(f"{len(session.turns)} turn(s) in current interview")
            continue
        if question.startswith("/save"):
            target_path = question[len("/save") :].strip() or save
            if not target_path:
                hx.warn("usage: /save <path.md|path.json>")
            else:
                saved = session.save(target_path)
                hx.ok(f"saved interview to {saved}")
            continue

        show_context(paths, question)
        turn = session.ask(question)
        if turn["thinking"]:
            hx.say(f"thinking: {' '.join(turn['thinking'].split())[:1500]}")
        for line in turn["invented"]:
            hx.warn(f"invented while thinking: {line}")
        print(f"\n{turn['reply']}\n")
        if save:
            session.save(save)
