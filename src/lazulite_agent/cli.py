from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import AgentConfig
from .deepseek_search import DeepSeekSearchClient
from .llm_client import OpenAICompatLLMClient
from .mcp_client import StudioMCPClient
from .outer_pipeline import OuterPipeline


def _cmd_check_env(cfg: AgentConfig) -> int:
    report: dict[str, object] = {
        "studio_mcp_url": cfg.studio_mcp_url,
        "llm_base_url": cfg.llm_base_url,
        "deepseek_api_key_set": bool(cfg.deepseek_api_key),
        "default_profile": cfg.policy.profile_name,
    }
    try:
        with StudioMCPClient(cfg.studio_mcp_url) as studio:
            tools = studio.list_tools()
            projs = studio.call_tool("list_projects", {}).parsed_json or {}
            report["studio_mcp_ok"] = True
            report["studio_tools_count"] = len(tools)
            report["studio_projects_count"] = len(projs.get("items") or [])
    except Exception as exc:
        report["studio_mcp_ok"] = False
        report["studio_mcp_error"] = str(exc)

    llm = OpenAICompatLLMClient(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    try:
        models = llm.list_models()
        report["llm_ok"] = True
        report["llm_models"] = [m.get("id") for m in (models.get("data") or [])]
    except Exception as exc:
        report["llm_ok"] = False
        report["llm_error"] = str(exc)
    finally:
        llm.close()

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_search(cfg: AgentConfig, query: str, count: int) -> int:
    client = DeepSeekSearchClient(
        api_key=cfg.deepseek_api_key,
        base_url=cfg.deepseek_base_url,
        max_results=count,
        block_timed_lyrics=cfg.block_timed_lyrics,
    )
    print(json.dumps(client.search(query, count=count), ensure_ascii=False, indent=2))
    return 0


def _cmd_prepare(cfg: AgentConfig, args: argparse.Namespace) -> int:
    run_dir = cfg.runs_dir / f"prepare_{args.project_id[:8]}"
    with StudioMCPClient(cfg.studio_mcp_url, evidence_dir=run_dir / "evidence") as studio:
        pipe = OuterPipeline(cfg, studio)
        art = pipe.run_stage0_prepare(
            args.project_id,
            run_dir,
            lyrics_path=Path(args.lyrics_file) if args.lyrics_file else None,
            extract_backing=args.extract_backing,
            build_candidates=args.with_candidates,
        )
        print(
            json.dumps(
                {
                    "project_id": art.project_id,
                    "revision": art.revision,
                    "primary_job_id": art.primary_job_id,
                    "candidate_job_ids": art.candidate_job_ids,
                    "line_count": len(art.lyrics_lines),
                    "run_dir": str(run_dir),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


def _apply_cli_overrides(cfg: AgentConfig, args: argparse.Namespace) -> AgentConfig:
    cfg.policy = cfg.policy.with_overrides(
        bootstrap_stage0=args.bootstrap_stage0,
        session_mode=args.session_mode,
        filter_mode=args.filter_mode,
        tool_policy=args.tool_policy,
        risk_cluster_size=args.risk_cluster_size,
        chunk_size=args.chunk_size,
        max_images_in_context=args.max_images,
        compact_threshold_tokens=args.compact_threshold,
        max_steps_refine=args.max_steps,
    )
    if args.session_mode == "continuous":
        cfg.policy = cfg.policy.with_overrides(stage_coupling="unified")
    elif args.session_mode in {"risk_clustered", "chunked"}:
        cfg.policy = cfg.policy.with_overrides(stage_coupling="staged")
    if args.max_tokens is not None:
        cfg.llm_max_tokens = args.max_tokens
    if args.allow_audio:
        cfg.allow_audio_excerpt = True
    return cfg


def _cmd_run_song(cfg: AgentConfig, args: argparse.Namespace) -> int:
    cfg = _apply_cli_overrides(cfg, args)
    llm = OpenAICompatLLMClient(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_s=cfg.llm_timeout_s,
        temperature=cfg.llm_temperature,
        top_p=cfg.llm_top_p,
        top_k=cfg.llm_top_k,
        min_p=cfg.llm_min_p,
        max_tokens=cfg.llm_max_tokens,
    )
    search = (
        DeepSeekSearchClient(
            api_key=cfg.deepseek_api_key,
            base_url=cfg.deepseek_base_url,
            max_results=cfg.search_max_results,
            max_chars=cfg.fetch_max_chars,
            block_timed_lyrics=cfg.block_timed_lyrics,
        )
        if cfg.deepseek_api_key
        else None
    )
    try:
        with StudioMCPClient(cfg.studio_mcp_url) as studio:
            pipe = OuterPipeline(cfg, studio, llm=llm, search=search)
            summary = pipe.run_song(
                args.project_id,
                song_title=args.title or "",
                lyrics_path=Path(args.lyrics_file) if args.lyrics_file else None,
                extract_backing=args.extract_backing,
                skip_reading_audit=args.skip_reading_audit,
            )
            print(
                json.dumps(
                    {
                        "profile": cfg.policy.profile_name,
                        "run_dir": str(summary.run_dir),
                        "initial_revision": summary.initial_revision,
                        "final_revision": summary.final_revision,
                        "chunks_run": summary.chunks_run,
                        "total_prompt_tokens": summary.total_prompt_tokens,
                        "total_completion_tokens": summary.total_completion_tokens,
                        "total_images_viewed": summary.total_images_viewed,
                        "validation": summary.validation,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
    finally:
        llm.close()
    return 0 if summary.validation.get("clean", True) else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lazulite-agent", description="Lazulite-Agent tunable lyric refinement harness")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="Verify Studio MCP, local LLM endpoint, and DeepSeek key")

    p_search = sub.add_parser("search", help="Smoke-test DeepSeek Search API")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--count", type=int, default=5)

    p_prep = sub.add_parser("prepare", help="Run deterministic Stage 0 preparation only")
    p_prep.add_argument("--project-id", required=True)
    p_prep.add_argument("--lyrics-file", default=None)
    p_prep.add_argument("--extract-backing", action="store_true")
    p_prep.add_argument("--with-candidates", action="store_true", help="Also generate complementary NF/MMS candidates")

    p_run = sub.add_parser("run-song", help="Run lyric alignment & refinement pipeline with tunable autonomy policy")
    p_run.add_argument("--project-id", required=True)
    p_run.add_argument("--title", default="")
    p_run.add_argument("--lyrics-file", default=None)
    p_run.add_argument("--extract-backing", action="store_true")
    p_run.add_argument("--skip-reading-audit", action="store_true")
    p_run.add_argument("--profile", choices=["strict", "balanced", "autonomous"], default=None)
    p_run.add_argument("--bootstrap-stage0", action=argparse.BooleanOptionalAction, default=None)
    p_run.add_argument("--session-mode", choices=["risk_clustered", "chunked", "continuous"], default=None)
    p_run.add_argument("--filter-mode", choices=["hard_skip", "advisory", "off"], default=None)
    p_run.add_argument("--tool-policy", choices=["minimal", "standard", "full"], default=None)
    p_run.add_argument("--risk-cluster-size", type=int, default=None)
    p_run.add_argument("--chunk-size", type=int, default=None)
    p_run.add_argument("--max-images", type=int, default=None, help="Max images kept in context (0 disables folding)")
    p_run.add_argument("--compact-threshold", type=int, default=None, help="Prompt token threshold to trigger checkpoint compaction (0 disables)")
    p_run.add_argument("--max-steps", type=int, default=None)
    p_run.add_argument("--max-tokens", type=int, default=None, help="Max output+reasoning tokens per LLM turn (default 65536)")
    p_run.add_argument("--allow-audio", action="store_true", help="Allow get_audio_excerpt tool (disabled by default)")

    args = parser.parse_args(argv)
    profile_arg = getattr(args, "profile", None)
    cfg = AgentConfig.from_env(profile=profile_arg)
    if args.command == "check-env":
        return _cmd_check_env(cfg)
    if args.command == "search":
        return _cmd_search(cfg, args.query, args.count)
    if args.command == "prepare":
        return _cmd_prepare(cfg, args)
    if args.command == "run-song":
        return _cmd_run_song(cfg, args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
