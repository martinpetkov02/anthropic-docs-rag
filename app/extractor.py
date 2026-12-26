"""Markdown → structured sections.

Mintlify's `.md` endpoint serves the original Markdown source — clean
headings, code blocks, lists, no chrome. We walk the Markdown line by
line, emitting one Section per heading boundary while tracking the
heading-path stack.

We strip Mintlify-specific MDX components that survive in the .md output:
  - `<CodeGroup>` ... `</CodeGroup>` — keep the inner code blocks, drop tags
  - `<Tip>...</Tip>`, `<Warning>...</Warning>` — keep inner content, drop tags
  - YAML/TOML frontmatter at the top — drop entirely
  - `---` separator after frontmatter / between sections — drop

We do NOT depend on trafilatura or BeautifulSoup here. The .md source is
clean Markdown; we just need to be careful with frontmatter and MDX tags.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from app.markdown_blocks import blocks,fence_opening,fence_closes

log = logging.getLogger(__name__)

# A Markdown ATX heading: 1-6 leading hashes, then space, then text.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_FIELD_RE = re.compile(r'^([ \t]*)[-+*]\s+`([A-Za-z_][A-Za-z0-9_.-]*)\s*[:=]\s*[^`]+`\s*$')
# Mintlify component tags that wrap content but contribute no semantic info.
# We strip the opening/closing tags but keep the inner content.
_COMPONENT_TAG_RE = re.compile(
    r"</?(?:CodeGroup|Tip|Warning|Note|Info|Check|Accordion|AccordionGroup|Steps|Step|Card|CardGroup|Tabs|Tab|Frame|Expandable|ParamField|ResponseField|Icon)\b[^>]*/?>"
)
# YAML frontmatter delimiters.
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    body: str
    kind: str = 'heading'


@dataclass(frozen=True)
class ParsedDocument:
    url: str
    title: str | None
    sections: list[Section]


def _strip_frontmatter(md: str) -> tuple[str, dict[str, str]]:
    """Remove YAML/TOML frontmatter and return it parsed as a flat dict.

    Returns (body, frontmatter_dict). Only key:value lines are extracted —
    we don't need full YAML support, just the title and description.
    """
    m = _FRONTMATTER_RE.match(md)
    if not m:
        return md, {}
    fm_text = m.group(1)
    body = md[m.end():]
    # Naive flat-key parse: "key: value" on each line. Good enough for
    # title/description; we don't care about nested YAML here.
    fm: dict[str, str] = {}
    for line in fm_text.splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            fm[k.strip()] = v.strip().strip("\"'")
    return body, fm


def _strip_components(md: str) -> str:
    """Remove Mintlify MDX component tags, keeping inner content."""
    return ''.join(block.text if block.kind=='code' else _COMPONENT_TAG_RE.sub('',block.text) for block in blocks(md))


def _split_into_sections(markdown: str) -> tuple[str | None, list[Section]]:
    """Walk Markdown line by line, emitting sections on heading boundaries.

    Code fences are tracked so we don't accidentally treat a `# foo` line
    inside a code block as a heading. Returns (page_title_from_h1, sections).
    """
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    fields: list[tuple[int,str]] = []
    current_body: list[str] = []
    current_path: tuple[str, ...] = ()
    current_kind = 'heading'
    page_title: str | None = None
    in_code_fence = False
    fence_marker: str | None = None

    def flush() -> None:
        # Strip leading/trailing horizontal rules (`---`) — Mintlify uses them
        # as visual separators after the page subtitle. They contribute no
        # information and clutter chunk previews.
        body_lines = current_body[:]
        while body_lines and body_lines[0].strip() in ("", "---", "***"):
            body_lines.pop(0)
        while body_lines and body_lines[-1].strip() in ("", "---", "***"):
            body_lines.pop()
        body = "\n".join(body_lines).strip('\r\n')
        if body:
            sections.append(Section(heading_path=current_path, body=body,kind=current_kind))

    for line in markdown.splitlines():
        # Track fenced code blocks: ``` or ~~~ on a line by itself, or with
        # a language tag right after.
        this_marker = fence_opening(line)
        if this_marker:
            if not in_code_fence:
                indent=len(line)-len(line.lstrip())
                if fields and indent<=fields[-1][0]:
                    flush();current_body=[]
                    while fields and fields[-1][0]>=indent:fields.pop()
                    current_path=tuple(heading for _,heading in stack)+tuple(name for _,name in fields)
                    current_kind='field' if fields else 'heading'
                in_code_fence = True
                fence_marker = this_marker
            elif fence_closes(line,fence_marker):
                in_code_fence = False
                fence_marker = None
            current_body.append(line)
            continue

        if in_code_fence:
            current_body.append(line)
            continue

        field=_FIELD_RE.match(line)
        if field:
            flush();current_body=[]
            indent=len(field.group(1).expandtabs(4))
            while fields and fields[-1][0]>=indent:fields.pop()
            fields.append((indent,field.group(2)))
            current_path=tuple(heading for _,heading in stack)+tuple(name for _,name in fields)
            current_kind='field'
            current_body.append(line)
            continue
        if fields and line.strip() and not _HEADING_RE.match(line):
            indent=len(line)-len(line.lstrip())
            if indent<=fields[-1][0]:
                flush();current_body=[]
                while fields and fields[-1][0]>=indent:fields.pop()
                current_path=tuple(heading for _,heading in stack)+tuple(name for _,name in fields)
                current_kind='field' if fields else 'heading'

        m = _HEADING_RE.match(line)
        if not m:
            current_body.append(line)
            continue

        # Heading line — close out the current section first.
        flush()
        current_body = []
        fields=[]
        current_kind='heading'

        level = len(m.group(1))
        heading = m.group(2).strip()

        if level == 1 and page_title is None:
            page_title = heading

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        current_path = tuple(h for _, h in stack)

    flush()
    if page_title is None:
        page_title=next((section.heading_path[0] for section in sections if section.heading_path),None)
    return page_title, sections


def parse(url: str, md: str) -> ParsedDocument:
    """Parse Markdown source into ParsedDocument(url, title, sections)."""
    body, frontmatter = _strip_frontmatter(md)
    body = _strip_components(body)
    h1_title, sections = _split_into_sections(body)

    # Frontmatter title wins over H1 if present (some pages put the title
    # only in frontmatter).
    title = frontmatter.get("title") or h1_title

    log.debug("parsed %s: %d sections (title=%r)", url, len(sections), title)
    return ParsedDocument(url=url, title=title, sections=sections)
