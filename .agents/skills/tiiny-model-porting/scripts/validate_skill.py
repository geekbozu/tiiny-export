#!/usr/bin/env python3
"""Validate an Agent Skill directory against the agentskills.io spec basics.

Usage:
    python3 validate_skill.py <skill-dir>

Checks:
  * SKILL.md exists and has YAML-ish frontmatter with name/description
  * name matches directory, lowercase/hyphen rules, length <=64
  * description length <=1024
  * all relative Markdown links resolve to files/directories
  * warns if SKILL.md exceeds the recommended 500 lines

Stdlib only; exits nonzero on errors.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def validate(skill_dir: Path) -> list[str]:
    errors: list[str] = []
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return [f"missing {skill_md}"]
    text = skill_md.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) > 500:
        errors.append(f"warning: SKILL.md is {len(lines)} lines (>500 recommended)")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not match:
        return errors + ["missing YAML frontmatter delimited by ---"]
    front = match.group(1)
    name_match = re.search(r"^name:\s*(.+?)\s*$", front, re.M)
    desc_match = re.search(r"^description:\s*(.+?)\s*$", front, re.M)
    if not name_match:
        errors.append("frontmatter missing name")
    else:
        name = name_match.group(1).strip().strip('"').strip("'")
        if len(name) > 64:
            errors.append(f"name too long: {len(name)} > 64")
        if not NAME_RE.match(name):
            errors.append(f"invalid name {name!r}: lowercase letters/numbers/hyphens only")
        if name != skill_dir.name:
            errors.append(f"name {name!r} does not match directory {skill_dir.name!r}")
    if not desc_match:
        errors.append("frontmatter missing description")
    else:
        desc = desc_match.group(1).strip().strip('"').strip("'")
        if not 0 < len(desc) <= 1024:
            errors.append(f"description length {len(desc)} not in 1..1024")
    for target in LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = target.split("#", 1)[0]
        if path and not (skill_dir / path).exists():
            errors.append(f"broken relative link: {target}")
    return errors


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: validate_skill.py <skill-dir>", file=sys.stderr)
        return 2
    skill_dir = Path(argv[1]).resolve()
    errors = validate(skill_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1
    print(f"PASS: {skill_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
