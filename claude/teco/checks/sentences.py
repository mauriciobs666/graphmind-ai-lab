"""Shared sentence splitter for the teco prompt-split checks (markdown aware)."""
import re
import subprocess

# Both baselines are read from git at BASE, never from the working tree: the K file has since
# been deleted.
BASE = "738e5ec8"
BASELINES = {"T": "claude/teco/teco.md", "K": "claude/teco/coordination-techniques.md"}


def norm(text):
    text = text.replace("**", "").replace("*", "")
    return re.sub(r"\s+", " ", text).strip()


def baseline(repo, path):
    return subprocess.run(["git", "-C", repo, "show", "%s:%s" % (BASE, path)],
                          capture_output=True, text=True, check=True).stdout


def blocks(text):
    """(heading, paragraph) pairs; wrapped lines are joined, list items and
    table rows stay separate, a leading frontmatter is its own lines."""
    lines = text.split("\n")
    heading, buf = "(top)", []
    out = []

    def flush():
        if buf:
            out.append((heading, " ".join(buf)))
            buf.clear()

    start = 0
    if lines and lines[0] == "---":
        end = lines.index("---", 1)
        for line in lines[1:end]:
            out.append(("(frontmatter)", line.strip()))
        start = end + 1
    for line in lines[start:]:
        s = line.strip()
        if not s or s in (">", "```") or re.fullmatch(r"[|: -]+", s):
            flush()
            continue
        if s.startswith("#") and re.match(r"#+ ", s):
            flush()
            heading = s.lstrip("# ")
            out.append((heading, heading))
            continue
        if s.startswith("|"):
            flush()
            out.append((heading, s))
            continue
        if re.match(r"([-*] |\d+\. |> )", s):
            flush()
            s = re.sub(r"^(> ?)?([-*] |\d+\. )?", "", s)
        buf.append(s)
    flush()
    return out


ABBR = r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\betc\.)"
SPLIT = re.compile(ABBR + r"(?:(?<=[.!?])|(?<=[.!?][\"”)*_])|(?<=[.!?]\*\*))\s+(?=[\"“(`*⏸]*[A-Z`])")


def sentences(text):
    """(heading, normalised sentence) pairs."""
    out = []
    for heading, para in blocks(text):
        parts = [para] if para.startswith("|") else SPLIT.split(para)
        out.extend((heading, norm(p)) for p in parts if norm(p))
    return out
