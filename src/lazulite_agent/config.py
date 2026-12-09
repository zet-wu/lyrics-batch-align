from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_optional_bool(raw: str | None) -> bool | None:
    if raw is None or not raw.strip():
        return None
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {raw!r}")


@dataclass
class ExecutionPolicy:
    """Tunable autonomy, chunking, triage, tool, and budget controls for any model tier."""

    profile_name: str = "strict"  # "strict" | "balanced" | "autonomous"
    bootstrap_stage0: bool = True
    stage_coupling: str = "staged"  # "staged" | "unified"
    session_mode: str = "risk_clustered"  # "risk_clustered" | "chunked" | "continuous"
    filter_mode: str = "hard_skip"  # "hard_skip" | "advisory" | "off"
    tool_policy: str = "minimal"  # "minimal" | "standard" | "full"
    enforce_line_scope: bool = True
    risk_cluster_size: int = 5
    chunk_size: int = 10
    chunk_overlap: int = 1
    max_steps_reading: int = 30
    max_steps_refine: int = 28
    max_images_in_context: int = 10  # 0 disables old-image folding
    compact_threshold_tokens: int = 0  # 0 disables checkpoint compaction
    duplicate_repeat_limit: int = 2
    reasoning_effort_reading: str = "low"
    reasoning_effort_refine: str = "high"
    prompt_style: str = "sop_guided"  # "sop_guided" | "principle_plus_triggers" | "goal_oriented"

    @classmethod
    def strict(cls) -> "ExecutionPolicy":
        return cls(
            profile_name="strict",
            bootstrap_stage0=True,
            stage_coupling="staged",
            session_mode="risk_clustered",
            filter_mode="hard_skip",
            tool_policy="minimal",
            enforce_line_scope=True,
            risk_cluster_size=5,
            chunk_size=10,
            chunk_overlap=1,
            max_steps_reading=30,
            max_steps_refine=28,
            max_images_in_context=10,
            compact_threshold_tokens=75000,
            duplicate_repeat_limit=2,
            reasoning_effort_reading="low",
            reasoning_effort_refine="high",
            prompt_style="sop_guided",
        )

    @classmethod
    def balanced(cls) -> "ExecutionPolicy":
        return cls(
            profile_name="balanced",
            bootstrap_stage0=True,
            stage_coupling="staged",
            session_mode="risk_clustered",
            filter_mode="advisory",
            tool_policy="standard",
            enforce_line_scope=False,
            risk_cluster_size=10,
            chunk_size=24,
            chunk_overlap=1,
            max_steps_reading=35,
            max_steps_refine=50,
            max_images_in_context=16,
            compact_threshold_tokens=95000,
            duplicate_repeat_limit=3,
            reasoning_effort_reading="low",
            reasoning_effort_refine="high",
            prompt_style="principle_plus_triggers",
        )

    @classmethod
    def autonomous(cls) -> "ExecutionPolicy":
        return cls(
            profile_name="autonomous",
            bootstrap_stage0=False,
            stage_coupling="unified",
            session_mode="continuous",
            filter_mode="off",
            tool_policy="full",
            enforce_line_scope=False,
            risk_cluster_size=0,
            chunk_size=0,
            chunk_overlap=0,
            max_steps_reading=60,
            max_steps_refine=160,
            max_images_in_context=10,
            compact_threshold_tokens=272000,
            duplicate_repeat_limit=4,
            reasoning_effort_reading="high",
            reasoning_effort_refine="high",
            prompt_style="goal_oriented",
        )

    @classmethod
    def from_profile(cls, name: str) -> "ExecutionPolicy":
        key = name.strip().lower()
        if key == "strict":
            return cls.strict()
        if key == "balanced":
            return cls.balanced()
        if key == "autonomous":
            return cls.autonomous()
        raise ValueError(f"Unknown execution profile: {name!r} (expected strict|balanced|autonomous)")

    def with_overrides(self, **kwargs: object) -> "ExecutionPolicy":
        updates = {k: v for k, v in kwargs.items() if v is not None}
        if not updates:
            return self
        return replace(self, **updates)


@dataclass
class AgentConfig:
    studio_mcp_url: str = "http://127.0.0.1:15174/mcp"
    llm_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "local"
    llm_model: str = "Qwen4-35B-A3B-UD-Q6_K_XL"
    llm_timeout_s: float = 300.0
    llm_temperature: float = 0.6
    llm_top_p: float = 0.95
    llm_top_k: int = 20
    llm_min_p: float = 0.0
    llm_max_tokens: int = 65536
    image_injection_mode: str = "tool_content"  # "tool_content" | "user_followup"

    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_timeout_s: float = 30.0
    search_max_results: int = 5
    fetch_max_chars: int = 6000
    block_timed_lyrics: bool = True

    policy: ExecutionPolicy = field(default_factory=ExecutionPolicy.strict)

    primary_alignment_model: str = "RomajiASR"
    complementary_alignment_models: tuple[str, ...] = ("NextFire", "MMS_FA")
    primary_vocal_model: str = "bs-karaoke"
    allow_audio_excerpt: bool = False

    project_root: Path = field(default_factory=lambda: Path("/home/wangzeyu/wangzeyu-nvme1/lyric-agent"))
    runs_dir: Path = field(default_factory=lambda: Path("/home/wangzeyu/wangzeyu-nvme1/lyric-agent/runs"))
    worker_prompt_override: Path | None = None

    @property
    def worker_prompt_path(self) -> Path:
        if self.worker_prompt_override is not None:
            return self.worker_prompt_override
        prompts_dir = self.project_root / "prompts"
        if self.policy.prompt_style == "principle_plus_triggers":
            return prompts_dir / "worker-balanced.md"
        if self.policy.prompt_style == "goal_oriented":
            return prompts_dir / "worker-autonomous.md"
        return prompts_dir / "local-worker-default.md"

    @classmethod
    def from_env(
        cls,
        env_file: Path | None = None,
        *,
        profile: str | None = None,
    ) -> "AgentConfig":
        root = Path(__file__).resolve().parents[2]
        _load_dotenv(env_file or (root / ".env"))

        profile_name = profile or os.getenv("LAZULITE_PROFILE", "strict")
        base_policy = ExecutionPolicy.from_profile(profile_name)

        max_steps_raw = os.getenv("LAZULITE_MAX_STEPS") or os.getenv("LAZULITE_MAX_STEPS_PER_CHUNK")
        policy = base_policy.with_overrides(
            bootstrap_stage0=_parse_optional_bool(os.getenv("LAZULITE_BOOTSTRAP_STAGE0")),
            stage_coupling=os.getenv("LAZULITE_STAGE_COUPLING") or None,
            session_mode=os.getenv("LAZULITE_SESSION_MODE") or None,
            filter_mode=os.getenv("LAZULITE_FILTER_MODE") or None,
            tool_policy=os.getenv("LAZULITE_TOOL_POLICY") or None,
            enforce_line_scope=_parse_optional_bool(os.getenv("LAZULITE_ENFORCE_LINE_SCOPE")),
            risk_cluster_size=(
                int(os.getenv("LAZULITE_RISK_CLUSTER_SIZE"))
                if os.getenv("LAZULITE_RISK_CLUSTER_SIZE")
                else None
            ),
            chunk_size=int(os.getenv("LAZULITE_CHUNK_SIZE")) if os.getenv("LAZULITE_CHUNK_SIZE") else None,
            chunk_overlap=(
                int(os.getenv("LAZULITE_CHUNK_OVERLAP")) if os.getenv("LAZULITE_CHUNK_OVERLAP") else None
            ),
            max_steps_reading=(
                int(os.getenv("LAZULITE_MAX_STEPS_READING"))
                if os.getenv("LAZULITE_MAX_STEPS_READING")
                else None
            ),
            max_steps_refine=int(max_steps_raw) if max_steps_raw else None,
            max_images_in_context=(
                int(os.getenv("LAZULITE_MAX_IMAGES_IN_CONTEXT"))
                if os.getenv("LAZULITE_MAX_IMAGES_IN_CONTEXT")
                else None
            ),
            compact_threshold_tokens=(
                int(os.getenv("LAZULITE_COMPACT_THRESHOLD_TOKENS"))
                if os.getenv("LAZULITE_COMPACT_THRESHOLD_TOKENS")
                else None
            ),
            duplicate_repeat_limit=(
                int(os.getenv("LAZULITE_DUPLICATE_REPEAT_LIMIT"))
                if os.getenv("LAZULITE_DUPLICATE_REPEAT_LIMIT")
                else None
            ),
            reasoning_effort_reading=os.getenv("LAZULITE_REASONING_EFFORT_READING") or None,
            reasoning_effort_refine=os.getenv("LAZULITE_REASONING_EFFORT") or None,
            prompt_style=os.getenv("LAZULITE_PROMPT_STYLE") or None,
        )

        prompt_override_raw = os.getenv("LAZULITE_WORKER_PROMPT")
        return cls(
            studio_mcp_url=os.getenv("STUDIO_MCP_URL", "http://127.0.0.1:15174/mcp"),
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
            llm_api_key=os.getenv("LLM_API_KEY", "local"),
            llm_model=os.getenv("LLM_MODEL", "Qwen4-35B-A3B-UD-Q6_K_XL"),
            llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "300")),
            llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "65536")),
            image_injection_mode=os.getenv("LLM_IMAGE_INJECTION_MODE", "tool_content"),
            deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
            deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            policy=policy,
            allow_audio_excerpt=bool(_parse_optional_bool(os.getenv("LAZULITE_ALLOW_AUDIO_EXCERPT")) or False),
            project_root=root,
            runs_dir=Path(os.getenv("LAZULITE_RUNS_DIR", str(root / "runs"))),
            worker_prompt_override=Path(prompt_override_raw) if prompt_override_raw else None,
        )
