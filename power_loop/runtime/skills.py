"""Skill loading from ``SKILL.md`` files.

Skills are Markdown files with YAML frontmatter. Each skill lives in its own
directory under ``skills_dir``::

    skills_dir/
    ├── python-expert/
    │   └── SKILL.md      # name: python-expert, description: ...
    └── security-reviewer/
        └── SKILL.md

The library ships with a :class:`SkillLoader` that parses these files and
provides ``get_descriptions()`` (for system prompts) and ``get_content()``
(for detailed instructions). A ``load_skill`` tool can be registered in
:class:`ToolRegistry` so the LLM can dynamically fetch skill content.
"""

from __future__ import annotations

import logging
import re
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from power_loop.contracts.tools import ToolDefinition
from power_loop.runtime.env import get_runtime_env
from power_loop.runtime.file_backend import (
    ResolvedFileTarget,
    is_local_file_backend,
    lexical_canonicalize_path,
)
from power_loop.runtime.pricing import Free

_yaml = import_module("yaml") if find_spec("yaml") else None
logger = logging.getLogger(__name__)

LOAD_SKILL_DEFINITION = ToolDefinition(pricing=Free("local"),
    name="load_skill",
    description=(
        "Load the full content of a skill by name. "
        "Use this when you need detailed instructions for a specific domain. "
        "Param: name (string) — the skill name (e.g. 'python-expert')."
    ),
    input_schema={
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Skill name to load"}},
        "required": ["name"],
    },
    required_params=("name",),
)


def _resolve_skills_dir(explicit: str | Path | None) -> Path:
    """Resolve the skills directory from config or POWER_LOOP_SKILLS_DIR."""
    runtime_env = get_runtime_env()
    remote = None if is_local_file_backend(runtime_env.file_backend) else runtime_env.file_backend
    if explicit is not None:
        if remote is not None:
            return lexical_canonicalize_path(explicit)
        path = Path(explicit).expanduser()
        path = path.resolve()
        if path.exists() and path.is_dir():
            return path
        raise FileNotFoundError(f"Skills directory does not exist: {path}")
    return runtime_env.require_skills_dir()


class SkillLoader:
    """Loads and caches ``SKILL.md`` files from a directory tree.

    Args:
        skills_dir: Path to the directory containing skill subdirectories.
            If ``None``, uses the env-var / default resolution chain.

    The loader scans for ``*/SKILL.md`` files and parses their YAML
    frontmatter. Each skill's ``name`` comes from its parent directory name.
    """

    def __init__(self, skills_dir: str | Path | None = None):
        runtime_env = get_runtime_env()
        self._remote_backend = (
            None if is_local_file_backend(runtime_env.file_backend) else runtime_env.file_backend
        )
        raw_dir = _resolve_skills_dir(skills_dir)
        self.skills_dir: Path = (
            lexical_canonicalize_path(raw_dir) if self._remote_backend is not None else raw_dir.resolve()
        )
        self.skills: dict[str, dict[str, Any]] = {}
        self._load_all()

    def reload(self) -> None:
        """Rescan the skills directory. Call after adding/removing skills."""
        self.skills.clear()
        self._load_all()

    # ── Internal ────────────────────────────────────────────────────────

    def _load_all(self) -> None:
        if self._remote_backend is not None:
            backend = self._remote_backend
            root_target = ResolvedFileTarget(
                root_kind="skills", root_path=str(self.skills_dir), rel_path=""
            )
            try:
                entries = backend.readdir(root_target)
            except Exception as exc:
                logger.warning("unable to list remote skills dir %s: %s", self.skills_dir, exc)
                return
            for entry in sorted(entries, key=lambda e: e.name):
                if not entry.is_dir or entry.is_symlink or entry.name.startswith("."):
                    continue
                rel = f"{entry.name}/SKILL.md"
                skill_target = ResolvedFileTarget(
                    root_kind="skills", root_path=str(self.skills_dir), rel_path=rel
                )
                try:
                    st = backend.lstat(skill_target)
                    if st is None or not st.is_file or st.is_symlink:
                        continue
                    max_skill_bytes = 2 * 1024 * 1024
                    data = backend.read_bytes(skill_target, max_bytes=max_skill_bytes + 1)
                    if len(data) > max_skill_bytes:
                        logger.warning("skipping oversized remote skill %s (>%d bytes)", rel, max_skill_bytes)
                        continue
                    text = data.decode("utf-8", errors="replace")
                except Exception as exc:
                    logger.warning("skipping unreadable remote skill %s: %s", rel, exc)
                    continue
                meta, body = self._parse_frontmatter(text)
                logical_path = str(self.skills_dir / entry.name / "SKILL.md")
                self.skills[entry.name] = {"meta": meta, "body": body, "path": logical_path}
            return

        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.glob("*/SKILL.md")):
            name = f.parent.name
            try:
                real_f = f.resolve()
                if not real_f.is_relative_to(self.skills_dir):
                    logger.warning("skipping symlinked skill escaping skills_dir: %s -> %s", f, real_f)
                    continue
            except OSError as exc:
                logger.warning("skipping unresolvable skill %s: %s", f, exc)
                continue
            # Read defensively (M-exec-skills-structured-1): a single non-UTF-8 SKILL.md (a binary
            # blob committed by mistake, a Latin-1/UTF-16 file) must not raise out of _load_all and
            # take down EVERY skill. errors="replace" tolerates bad bytes; OSError skips the file.
            try:
                text = real_f.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("skipping unreadable skill %s: %s", f, exc)
                continue
            meta, body = self._parse_frontmatter(text)
            self.skills[name] = {"meta": meta, "body": body, "path": str(real_f)}

    @staticmethod
    def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
        match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)", text, re.DOTALL)
        if not match:
            return {}, text.strip()
        raw_fm = match.group(1)
        body = match.group(2).strip()
        if _yaml is None or len(raw_fm) > 65536:
            return {}, body
        try:
            yaml_mod: Any = _yaml

            class _SafeNoAliasLoader(yaml_mod.SafeLoader):
                def compose_node(self, parent: Any, index: Any) -> Any:
                    if self.check_event(yaml_mod.AliasEvent):
                        raise yaml_mod.composer.ComposerError(
                            None, None, "YAML aliases are not allowed in skill frontmatter",
                            self.peek_event().start_mark,
                        )
                    return super().compose_node(parent, index)

            meta = yaml_mod.load(raw_fm, Loader=_SafeNoAliasLoader)
            if not isinstance(meta, dict):
                meta = {}
        except Exception:
            meta = {}
        return meta, body

    # ── Public API ──────────────────────────────────────────────────────

    @property
    def names(self) -> list[str]:
        """Sorted list of available skill names."""
        return sorted(self.skills.keys())

    def get_descriptions(self) -> str:
        """One-line-per-skill summary suitable for system prompts."""
        if not self.skills:
            return "(no skills available)"
        lines = ["Available skills:"]
        for name in sorted(self.skills):
            s = self.skills[name]
            desc = s["meta"].get("description", "No description")
            lines.append(f"  - {name}: {desc}")
        return "\n".join(lines)

    def get_content(self, name: str) -> str:
        """Full instructions for a skill, including execution context."""
        skill = self.skills.get(name)
        if not skill:
            available = ", ".join(sorted(self.skills))
            return f"Error: Unknown skill '{name}'. Available: {available}"
        skill_path = (
            lexical_canonicalize_path(skill["path"])
            if self._remote_backend is not None
            else Path(skill["path"]).resolve()
        )
        skill_root = skill_path.parent
        runtime_env = get_runtime_env()
        workspace = runtime_env.workspace_dir or "(not configured)"
        home = runtime_env.home_dir or "(not configured)"
        return (
            f'<skill name="{name}" path="{skill["path"]}">\n'
            f"Source: {skill['path']}\n\n"
            "[Execution Context]\n"
            f"- Workspace (user project): {workspace}\n"
            f"- Runtime home: {home}\n"
            f"- Skill root: {skill_root}\n"
            "- Rules:\n"
            f"  1) Run skill-relative commands from skill root: {skill_root}\n"
            f"  2) Prefer absolute paths when applicable.\n"
            "  3) Output files go to workspace.\n"
            "  4) Do not search outside workspace/skill root unless requested.\n\n"
            f"{skill['body']}\n"
            "</skill>"
        )

    def build_system_prompt_section(self) -> str:
        """A section to append to ``AgentLoopConfig.system_prompt``.

        Includes skill descriptions in a compact format the LLM can parse.
        """
        if not self.skills:
            return ""
        parts = ["## Available Skills"]
        parts.append(
            "You have a `load_skill` tool. Call `load_skill(name=\"...\")` "
            "to get detailed instructions for any skill below.\n"
        )
        parts.append(self.get_descriptions())
        return "\n".join(parts)

    # ── Tool handler ────────────────────────────────────────────────────

    def handle_load_skill(self, name: str) -> str:
        """Handler for the ``load_skill`` tool. Returns the skill's full content."""
        from power_loop.runtime.runtime_state import get_tool_runtime_context
        from power_loop.tools.default_tools import _session_allowed_skills

        clean_name = (name or "").strip()
        if "\x00" in clean_name:
            return f"Error: Unknown skill '{clean_name}'."
        allowed_skills = _session_allowed_skills(get_tool_runtime_context())
        if allowed_skills is not None and clean_name not in allowed_skills:
            return f"Error: Skill '{clean_name}' is not allowed in this session."
        return self.get_content(clean_name)


# Module-level cache for backward compatibility.
_default_loaders: dict[Path, SkillLoader] = {}


def get_default_loader() -> SkillLoader:
    """Return a cached :class:`SkillLoader` for the current runtime env."""
    runtime_env = get_runtime_env()
    if not is_local_file_backend(runtime_env.file_backend):
        return SkillLoader(runtime_env.require_skills_dir())
    skills_dir = _resolve_skills_dir(None)
    loader = _default_loaders.get(skills_dir)
    if loader is None:
        loader = SkillLoader(skills_dir)
        _default_loaders[skills_dir] = loader
    return loader


def register_skill_tools(registry, *, skills_dir: str | Path | None = None) -> SkillLoader:
    """Register the ``load_skill`` tool in the given registry.

    Returns the :class:`SkillLoader` instance so callers can inspect or
    inject the skill descriptions into the system prompt.
    """
    loader = SkillLoader(skills_dir)
    from power_loop.tools.skill_contract import SkillTool
    registry.register(LOAD_SKILL_DEFINITION, SkillTool(loader.handle_load_skill))
    return loader


__all__ = [
    "LOAD_SKILL_DEFINITION",
    "SkillLoader",
    "get_default_loader",
    "register_skill_tools",
]
