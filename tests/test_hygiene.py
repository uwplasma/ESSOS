"""Tracked text must not contain machine paths or AI-assistant mentions."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "machine path": r"/Users/|/home/(?!runner)[a-z]|/private/tmp|/data\d+/|C:\\Users",
    "AI mention": r"Co-Authored-By|Generated with|Claude|Anthropic|ChatGPT|\bGPT\b|OpenAI|Gemini|Codex|Copilot",
}


def test_tracked_text_is_clean():
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    bad = []
    for rel in filter(None, tracked.split("\0")):
        if rel == Path(__file__).relative_to(ROOT).as_posix():
            continue
        try:
            text = (ROOT / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        bad += [f"{rel}: {name}: {m.group(0)}" for name, pattern in PATTERNS.items() for m in re.finditer(pattern, text)]
    assert not bad, "\n".join(bad[:20])
