"""Skills loader for agent capabilities."""

import json
import os
import re
import shutil
from pathlib import Path

# Default builtin skills directory (relative to this file)
BUILTIN_SKILLS_DIR = Path(__file__).parent.parent / "skills"


class SkillsLoader:
    """
    Loader for agent skills.

    Skills are markdown files (SKILL.md) that teach the agent how to use
    specific tools or perform certain tasks.
    """

    def __init__(self, workspace: Path, builtin_skills_dir: Path | None = None):
        self.workspace = workspace
        self.workspace_skills = workspace / "skills" # 用户工作目录的skills文件夹
        self.builtin_skills = builtin_skills_dir or BUILTIN_SKILLS_DIR # nanobot 内置技能目录

    # [
    #   {"name": "summarize", "path": ".../SKILL.md", "source": "workspace"},
    #   {"name": "xxx", "path": ".../SKILL.md", "source": "builtin"},
    # ]
    def list_skills(self, filter_unavailable: bool = True) -> list[dict[str, str]]:
        """
        List all available skills.

        Args:
            filter_unavailable: If True, filter out skills with unmet requirements.

        Returns:
            List of skill info dicts with 'name', 'path', 'source'.
        """
        skills = []
        # name是文件夹的名字，path是SKILL.md的路径，source是来源（workspace或builtin）
        # 1. 先扫描工作区里的 skills 目录。
        # 这里的 skill 目录优先级最高，如果和内置 skill 同名，优先使用工作区版本。
        if self.workspace_skills.exists():
            for skill_dir in self.workspace_skills.iterdir():
                if skill_dir.is_dir():
                    skill_file = skill_dir / "SKILL.md"
                    if skill_file.exists():
                        skills.append({"name": skill_dir.name, "path": str(skill_file), "source": "workspace"})

        # 2. 再扫描 nanobot 自带的内置 skills。
        # 只有当内置 skill 不和前面工作区 skill 重名时，才加入结果。
        if self.builtin_skills and self.builtin_skills.exists():
            for skill_dir in self.builtin_skills.iterdir():
                if skill_dir.is_dir():
                    skill_file = skill_dir / "SKILL.md"
                    if skill_file.exists() and not any(s["name"] == skill_dir.name for s in skills):
                        skills.append({"name": skill_dir.name, "path": str(skill_file), "source": "builtin"})

        # 3. 如果不需要过滤，直接返回找到的全部 skill。
        # 例如有些 skill 可能依赖某些命令行工具或环境变量，即使暂时不可用，也先展示出来。
        if not filter_unavailable:
            return skills

        # 4. 如果需要过滤，就逐个检查 skill 的依赖是否满足。
        # 只有依赖满足的 skill 才会出现在最终返回值中。
        available_skills = []
        for skill in skills:
            skill_meta = self._get_skill_meta(skill["name"])
            if self._check_requirements(skill_meta):
                available_skills.append(skill)

        return available_skills

    # 加载 skill 内容，优先从 workspace 加载，如果没有，再从 builtin 目录加载
    def load_skill(self, name: str) -> str | None:
        """
        Load a skill by name.

        Args:
            name: Skill name (directory name).

        Returns:
            Skill content or None if not found.
        """
        # Check workspace first
        workspace_skill = self.workspace_skills / name / "SKILL.md"
        if workspace_skill.exists():
            return workspace_skill.read_text(encoding="utf-8")

        # Check built-in
        if self.builtin_skills:
            builtin_skill = self.builtin_skills / name / "SKILL.md"
            if builtin_skill.exists():
                return builtin_skill.read_text(encoding="utf-8")

        return None

    # 将 Skills 列表的内容组装成context
    # 每个Skill 去掉头部的 frontmatter，只保留纯内容，并在开头增加 Skill name，最后拼接成一个字符串返回。
    # 这个字符串适合放在 agent context 中展示，让模型了解当前有哪些技能可用，以及它们的内容是什么。
    # ### Skill: summarize
    ## Content of summarize skill...
    ## ...
    ## ### Skill: xxx    
    def load_skills_for_context(self, skill_names: list[str]) -> str:
        """
        Load specific skills for inclusion in agent context.

        Args:
            skill_names: List of skill names to load.

        Returns:
            Formatted skills content.
        """
        parts = []
        for name in skill_names:
            content = self.load_skill(name)
            if content:
                content = self._strip_frontmatter(content)
                parts.append(f"### Skill: {name}\n\n{content}")

        return "\n\n---\n\n".join(parts) if parts else ""

    # <skills>
    #   <skill available="true">
    #     <name>summarize</name>
    #     <description>...</description>
    #     <location>d:\git\nanobot\nanobot\skills\summarize\SKILL.md</location>
    #   </skill>
    #   <skill available="false">
    #     <name>xxx</name>
    #     <description>...</description>
    #     <location>...</location>
    #     <requires>CLI: ffmpeg, ENV: OPENAI_API_KEY</requires>
    #   </skill>
    # </skills>
    def build_skills_summary(self) -> str:
        """
        Build a summary of all skills (name, description, path, availability).

        This is used for progressive loading - the agent can read the full
        skill content using read_file when needed.

        Returns:
            XML-formatted skills summary.
        """
        all_skills = self.list_skills(filter_unavailable=False)
        if not all_skills:
            return ""

        def escape_xml(s: str) -> str:
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        lines = ["<skills>"]
        for s in all_skills:
            name = escape_xml(s["name"])
            path = s["path"]
            desc = escape_xml(self._get_skill_description(s["name"]))
            skill_meta = self._get_skill_meta(s["name"])
            available = self._check_requirements(skill_meta)

            lines.append(f"  <skill available=\"{str(available).lower()}\">")
            lines.append(f"    <name>{name}</name>")
            lines.append(f"    <description>{desc}</description>")
            lines.append(f"    <location>{path}</location>")

            # Show missing requirements for unavailable skills
            if not available:
                missing = self._get_missing_requirements(skill_meta)
                if missing:
                    lines.append(f"    <requires>{escape_xml(missing)}</requires>")

            lines.append("  </skill>")
        lines.append("</skills>")

        return "\n".join(lines)

    def _get_missing_requirements(self, skill_meta: dict) -> str:
        """Get a description of missing requirements."""
        missing = []
        requires = skill_meta.get("requires", {})

        # 检查 skill 依赖的命令行工具是否存在。
        # 不存在时记录成 "CLI: xxx" 的形式。
        for b in requires.get("bins", []):
            if not shutil.which(b):
                missing.append(f"CLI: {b}")

        # 检查 skill 依赖的环境变量是否已设置。
        # 未设置时记录成 "ENV: xxx" 的形式。
        for env in requires.get("env", []):
            if not os.environ.get(env):
                missing.append(f"ENV: {env}")

        # 最终把所有缺失项拼成一个字符串返回，
        # 例如："CLI: ffmpeg, ENV: OPENAI_API_KEY"
        return ", ".join(missing)

    def _get_skill_description(self, name: str) -> str:
        """Get the description of a skill from its frontmatter."""
        meta = self.get_skill_metadata(name)
        if meta and meta.get("description"):
            return meta["description"]
        return name  # Fallback to skill name

    # 去掉 frontmatter，保留纯内容，方便在 agent context 中展示技能内容时，不带前面描述性的元信息
    def _strip_frontmatter(self, content: str) -> str:
        """Remove YAML frontmatter from markdown content."""
        if content.startswith("---"):
            match = re.match(r"^---\n.*?\n---\n", content, re.DOTALL)
            if match:
                return content[match.end():].strip()
        return content

    def _parse_nanobot_metadata(self, raw: str) -> dict:
        """Parse skill metadata JSON from frontmatter (supports nanobot and openclaw keys)."""
        # front matter 里的 metadata 字段本身是一个 JSON 字符串，
        # 这里负责把这个字符串再解析成 Python 字典。
        #
        # 例如：
        # metadata: {"nanobot":{"requires":{"bins":["summarize"]}}}
        #
        # 解析后会优先返回 data["nanobot"]；
        # 如果没有 nanobot，也兼容旧字段 data["openclaw"]。
        # 如果 JSON 非法，或者结构不是字典，则返回空字典。
        try:
            data = json.loads(raw)
            return data.get("nanobot", data.get("openclaw", {})) if isinstance(data, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}

    def _check_requirements(self, skill_meta: dict) -> bool:
        """Check if skill requirements are met (bins, env vars)."""
        requires = skill_meta.get("requires", {})

        # 检查 skill 依赖的命令行工具是否都存在。
        # 只要有一个找不到，就直接返回 False。
        for b in requires.get("bins", []):
            if not shutil.which(b):
                return False

        # 检查 skill 依赖的环境变量是否都已设置。
        # 只要有一个缺失，也直接返回 False。
        for env in requires.get("env", []):
            if not os.environ.get(env):
                return False

        # 依赖都满足时，返回 True。
        return True

    def _get_skill_meta(self, name: str) -> dict:
        """Get nanobot metadata for a skill (cached in frontmatter)."""
        # 先读取 SKILL.md front matter 里的第一层元数据。
        # get_skill_metadata 返回的是类似 {"name": "...", "metadata": "..."} 的字典，
        # 其中 metadata 字段本身还是一个 JSON 字符串。
        meta = self.get_skill_metadata(name) or {}

        # 再把 metadata 字段里的 JSON 字符串解析成 nanobot 专用配置字典。
        # 如果 skill 不存在、没有 metadata 字段，或者解析失败，最终会返回空字典 {}。
        return self._parse_nanobot_metadata(meta.get("metadata", ""))

    def get_always_skills(self) -> list[str]:
        """Get skills marked as always=true that meet requirements."""
        result = []

        # 先取出当前可用的 skill。
        # 这里复用了 list_skills(filter_unavailable=True)，
        # 所以依赖不满足的 skill 不会进入后续判断。
        for s in self.list_skills(filter_unavailable=True):

            # 读取 front matter 第一层元数据。
            meta = self.get_skill_metadata(s["name"]) or {}

            # 把 metadata 字段里的 JSON 字符串解析成 nanobot 专用配置。
            skill_meta = self._parse_nanobot_metadata(meta.get("metadata", ""))

            # 兼容两种写法：
            # 1. metadata 里的 nanobot.always / openclaw.always
            # 2. front matter 顶层直接写 always
            #
            # 只要其中任意一种为真，就把这个 skill 加入 always skills。
            if skill_meta.get("always") or meta.get("always"):
                result.append(s["name"])
        return result

    # 将Skill的front matter元信息转成一个字典，方便后续检查依赖和展示技能信息。
    # {
    #     "name": "summarize",
    #     "description": "Summarize or extract text/transcripts from URLs, podcasts, and local files (great fallback for “transcribe this YouTube/video”).",
    #     "homepage": "https://summarize.sh",
    #     "metadata": '{"nanobot":{"emoji":"🧾","requires":{"bins":["summarize"]},"install":[{"id":"brew","kind":"brew","formula":"steipete/tap/summarize","bins":["summarize"],"label":"Install summarize (brew)"}]}}'
    # }
    def get_skill_metadata(self, name: str) -> dict | None:
        """
        Get metadata from a skill's frontmatter.

        Args:
            name: Skill name.

        Returns:
            Metadata dict or None.
        """
        content = self.load_skill(name)
        if not content:
            return None

        if content.startswith("---"):
            match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
            if match:
                # Simple YAML parsing
                metadata = {}
                for line in match.group(1).split("\n"):
                    if ":" in line:
                        key, value = line.split(":", 1)
                        metadata[key.strip()] = value.strip().strip('"\'')
                return metadata

        return None
