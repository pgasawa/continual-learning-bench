"""Continual Learning Bench adapter for RIKA (https://github.com/RunRiotComeOn/RIKA)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import litellm

litellm.suppress_debug_info = True

from ...artifacts import register_artifact_exporter
from ...interface import (
    ContinualLearningSystem,
    Observation,
    Query,
    Response,
)
from ...registry import register_system
from ...usage import UsageEvent


def _import_rika_system(rika_path: Optional[str] = None):
    if rika_path:
        resolved = str(Path(rika_path).expanduser().resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
    try:
        from rika.clbench import RIKASystem  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "RIKA is not installed. Install it via `uv sync --extra rika` or "
            "`pip install git+https://github.com/RunRiotComeOn/RIKA.git`, or pass "
            "`--system.rika-path /path/to/RIKA`."
        ) from exc
    return RIKASystem


@register_system("rika")
class RIKABenchSystem(ContinualLearningSystem):
    """RIKA continual learning system wrapper for official `clbench` CLI runs."""

    supports_baseline: bool = True
    parallel_safe: bool = True

    def __init__(
        self,
        model: str = "google/gemini-3-flash-preview",
        provider: str = "openrouter",
        reasoning_effort: str = "high",
        action_effort: Optional[str] = None,
        rika_effort: Optional[str] = None,
        batch_size: Optional[int] = None,
        immediate_max_score: int = 2,
        deferred_max_score: int = 5,
        relation_chunk_size: int = 64,
        max_tokens: int = 24576,
        timeout: float = 420.0,
        commit_on_final: bool = False,
        rika_path: Optional[str] = None,
        name: str = "rika",
    ):
        self._name = name
        self.model = model
        self.provider = provider
        self.reasoning_effort = reasoning_effort
        self.action_effort = action_effort
        self.rika_effort = rika_effort
        self.batch_size = batch_size
        self.immediate_max_score = immediate_max_score
        self.deferred_max_score = deferred_max_score
        self.relation_chunk_size = relation_chunk_size
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.commit_on_final = commit_on_final
        self.rika_path = rika_path

        self._work_dir: Optional[Path] = None
        self._calls_log: Optional[Path] = None
        self._log_offset: int = 0
        self._inner: Any = None
        self._rebuild_inner()

    @staticmethod
    def _effort_body(effort: Optional[str]) -> Optional[dict[str, Any]]:
        eff = (effort or "").strip().lower()
        if eff in ("", "none", "default", "off"):
            return None
        return {"reasoning": {"effort": eff}}

    def _rebuild_inner(self) -> None:
        if self._work_dir is not None and self._work_dir.exists():
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = Path(tempfile.mkdtemp(prefix="clbench_rika_"))
        self._calls_log = self._work_dir / "calls.jsonl"
        self._log_offset = 0

        RIKASystem = _import_rika_system(self.rika_path)
        act_extra = self._effort_body(
            self.action_effort if self.action_effort is not None else self.reasoning_effort
        )
        rika_extra = self._effort_body(
            self.rika_effort if self.rika_effort is not None else self.reasoning_effort
        )
        self._inner = RIKASystem(
            model=self.model,
            provider=self.provider,
            batch_size=self.batch_size,
            immediate_max_score=self.immediate_max_score,
            deferred_max_score=self.deferred_max_score,
            relation_chunk_size=self.relation_chunk_size,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
            commit_on_final=self.commit_on_final,
            output_dir=str(self._work_dir),
            log_calls_path=str(self._calls_log),
            action_extra_body=act_extra,
            rika_extra_body=rika_extra,
        )

    def _drain_usage_events(self) -> None:
        if self._calls_log is None or not self._calls_log.exists():
            return
        with self._calls_log.open("r", encoding="utf-8") as f:
            f.seek(self._log_offset)
            chunk = f.read()
            self._log_offset = f.tell()
        for line in chunk.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            usage = rec.get("usage") or {}
            in_tok = usage.get("prompt_tokens")
            out_tok = usage.get("completion_tokens")
            tot_tok = usage.get("total_tokens")
            r_tok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            cost = usage.get("cost")
            op = str(rec.get("operation") or "rika")
            model = str(rec.get("model") or self.model)
            self.record_usage_event(
                UsageEvent(
                    model=model,
                    call_type=op,
                    input_tokens=int(in_tok) if isinstance(in_tok, (int, float)) else None,
                    output_tokens=int(out_tok) if isinstance(out_tok, (int, float)) else None,
                    total_tokens=int(tot_tok) if isinstance(tot_tok, (int, float)) else None,
                    reasoning_tokens=int(r_tok) if isinstance(r_tok, (int, float)) else None,
                    cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
                )
            )

    def respond(self, query: Query) -> Response:
        resp = self._inner.respond(query)
        self._drain_usage_events()
        return Response(action=resp.action, metadata=dict(resp.metadata or {}))

    def observe(
        self, observation: Observation, next_query: Optional[Query] = None
    ) -> None:
        self._inner.observe(observation, next_query=next_query)
        self._drain_usage_events()

    def reset(self) -> None:
        self._drain_usage_events()
        self._rebuild_inner()

    def get_run_artifacts(self) -> Optional[dict[str, Any]]:
        if self._inner is None or getattr(self._inner, "_rika", None) is None:
            return None
        state = self._inner.rika.state
        rendered = state.render()
        return {
            "artifact_type": "rika",
            "memory_backend": "rika",
            "rika_batch": state.batch,
            "total_claims": len(state.claims),
            "admitted_claims": sum(
                1 for c in state.claims.values() if c.admitted(state.config)
            ),
            "knowledge_markdown": rendered,
            "memory_files": {"knowledge.md": rendered},
        }

    @property
    def name(self) -> str:
        return self._name


def _build_rika_manifest(artifacts: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "rika",
        "rika_batch": artifacts.get("rika_batch", 0),
        "admitted_claims": artifacts.get("admitted_claims", 0),
        "total_claims": artifacts.get("total_claims", 0),
    }


def _save_rika_artifacts(artifacts: dict[str, Any], trace_path: Path) -> Path:
    out_dir = trace_path.parent / f"{trace_path.stem}_rika"
    out_dir.mkdir(parents=True, exist_ok=True)
    md = str(artifacts.get("knowledge_markdown") or "")
    (out_dir / "knowledge.md").write_text(md, encoding="utf-8")
    summary = {
        k: v
        for k, v in artifacts.items()
        if k not in ("knowledge_markdown", "memory_files")
    }
    (out_dir / "rika_artifacts.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out_dir


register_artifact_exporter(
    "rika",
    build_manifest=_build_rika_manifest,
    save=_save_rika_artifacts,
)
