"""
Sienna's long-term memory: things you taught her or asked her to remember.

Stored in memory.json next to this file (it's personal, so .gitignore skips it).
Every request includes these notes in her instructions, so she uses them.

Three kinds of entries:
  skill  - "how to do X", learned by watching you ("watch what I'm doing")
  fact   - anything you said to remember ("remember that my browser is Firefox")
  lesson - what she worked out herself after you corrected her mid-task
"""

import json
import os
import time

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.json")
MAX_IN_PROMPT = 25          # only the newest notes go into each request


def load():
    try:
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def _save(items):
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)


def add_skill(task, how):
    items = load()
    # Re-teaching the same task replaces the old version.
    items = [i for i in items if not (i["kind"] == "skill" and i["task"].lower() == task.lower())]
    items.append({"kind": "skill", "task": task, "how": how, "when": time.strftime("%Y-%m-%d %H:%M")})
    _save(items)


def add_fact(text):
    items = load()
    items.append({"kind": "fact", "text": text.strip().rstrip(".!"),
                  "when": time.strftime("%Y-%m-%d %H:%M")})
    _save(items)


def add_lesson(text):
    """Something she worked out from being corrected (saved automatically)."""
    items = load()
    if any(i["kind"] == "lesson" and i["text"].lower() == text.lower() for i in items):
        return                                   # already knows it
    items.append({"kind": "lesson", "text": text.strip(), "when": time.strftime("%Y-%m-%d %H:%M")})
    _save(items)


def forget_last():
    """Remove the newest note. Returns it (or None if memory was empty)."""
    items = load()
    if not items:
        return None
    last = items.pop()
    _save(items)
    return last


def describe(item):
    return f"how to {item['task']}" if item["kind"] == "skill" else f"that {item['text']}"


def prompt_text():
    """The memory section added to Sienna's instructions."""
    items = load()[-MAX_IN_PROMPT:]
    if not items:
        return ""
    lines = ["", "Things the user taught you or asked you to remember. When a request",
             "matches one of these, follow it - it's how the user wants it done:"]
    for i in items:
        if i["kind"] == "skill":
            lines.append(f"- To {i['task']}: {i['how']}")
        elif i["kind"] == "lesson":
            lines.append(f"- Lesson from a past mistake: {i['text']}")
        else:
            lines.append(f"- Remember: {i['text']}")
    return "\n".join(lines)
