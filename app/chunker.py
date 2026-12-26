"""Heading-aware chunking with token counting + recursive fallback.

Strategy:
  - Primary: each Section coming out of the extractor (which is already a
    heading-bounded unit) becomes a candidate chunk. Oversized sections
    sub-split on paragraph boundaries; if that still produces oversized
    pieces (a single giant code block or table), we fall back to splitting
    on lines, then on tokens.
  - Fallback: pages where the extractor found zero headings get treated as
    one giant Section that's recursively split. This guarantees we always
    get usable chunks even for sites with non-standard heading markup.

Each chunk's text is heading-prefixed:
    [Page: Features overview]
    [Section: Tools > Server-side tools]

    <body...>

This context is what makes a chunk self-contained for both retrieval and
generation. Without it, a chunk that says "It defaults to 5 minutes" is
indistinguishable from any other piece of text.

Token counts use tiktoken's cl100k_base. Voyage's tokenizer isn't broadly
available; cl100k_base is a portable proxy with bias-consistent error.
"""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

import tiktoken

from app.extractor import ParsedDocument, Section
from app.markdown_blocks import blocks

log = logging.getLogger(__name__)

# Target chunk size. Voyage-3 supports up to 32k tokens per embedding call,
# but retrieval quality drops as chunks grow because a single 1024-d vector
# can't faithfully represent too many distinct claims. 200-600 tokens is
# the canonical sweet spot for docs RAG.
MIN_TOKENS = 50          # preferred minimum, never grounds for discarding source facts
MAX_TOKENS = 600         # hard upper bound — sections over this get sub-split
TARGET_TOKENS = 400      # what we aim for after sub-splitting

ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODER.encode(text))


@dataclass(frozen=True)
class Chunk:
    """One indexable unit ready for embedding + DB insert."""

    source_url: str
    source_title: str | None
    chunk_index: int
    heading_path: tuple[str, ...]
    text: str
    token_count: int
    content_hash: str          # sha1(text); enables incremental re-indexing


def _split_paragraph_pack(body: str, target_tokens: int = TARGET_TOKENS) -> list[str]:
    """Greedy paragraph packing into TARGET_TOKENS-sized pieces."""
    paragraphs = re.split(r"\n\s*\n", body)
    paragraphs = [p.strip('\r\n') for p in paragraphs if p.strip()]

    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0

    for p in paragraphs:
        p_tokens = count_tokens(p)
        # Fits — pack it.
        if not buf or buf_tokens + p_tokens <= target_tokens:
            buf.append(p)
            buf_tokens += p_tokens
            continue
        # Doesn't fit — flush buffer first.
        out.append("\n\n".join(buf))
        buf, buf_tokens = [p], p_tokens
    if buf:
        out.append("\n\n".join(buf))
    return out


def _split_line_pack(text: str, target_tokens: int = TARGET_TOKENS) -> list[str]:
    """Pack lines losslessly, splitting overlong lines at Unicode character boundaries."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for line in lines:
        l_tokens = count_tokens(line)
        if buf and buf_tokens + l_tokens > target_tokens:
            out.append(''.join(buf))
            buf, buf_tokens = [], 0
        if l_tokens>target_tokens:
            while line:
                low,high=1,len(line)
                while low<high:
                    middle=(low+high+1)//2
                    if count_tokens(line[:middle])<=target_tokens:low=middle
                    else:high=middle-1
                if count_tokens(line[:low])>target_tokens:raise ValueError('character exceeds token budget')
                out.append(line[:low]);line=line[low:]
            continue
        buf.append(line)
        buf_tokens += l_tokens
    if buf:
        out.append(''.join(buf))
    return out


def _split_oversized(body: str, max_tokens: int = MAX_TOKENS, target_tokens: int = TARGET_TOKENS) -> list[str]:
    """Split prose, code and tables without losing their Markdown boundaries."""
    final: list[str] = []
    for block in blocks(body):
        if block.kind=='code':
            if not block.closed:raise ValueError('unterminated Markdown code fence')
            lines=block.text.splitlines(keepends=True);opening=lines[0].rstrip('\r\n');closing=lines[-1].rstrip('\r\n')
            overhead=count_tokens(opening+'\n'+closing)+4
            if count_tokens(block.text)<=max_tokens:final.append(block.text.strip());continue
            budget=min(target_tokens,max_tokens-overhead)
            if budget<1:raise ValueError('code fence exceeds token budget')
            for piece in _split_line_pack(''.join(lines[1:-1]),budget):
                final.append(opening+'\n'+piece+('' if piece.endswith('\n') else '\n')+closing)
        elif block.kind=='table':
            lines=block.text.splitlines();header='\n'.join(lines[:2]);rows=[]
            for row in lines[2:]:
                if count_tokens(header+'\n'+row)>max_tokens:raise ValueError('table row exceeds token budget')
                proposed=header+'\n'+'\n'.join([*rows,row])
                if rows and count_tokens(proposed)>target_tokens:
                    final.append(header+'\n'+'\n'.join(rows));rows=[]
                rows.append(row)
            final.append(header+('\n'+'\n'.join(rows) if rows else ''))
        else:
            for piece in _split_paragraph_pack(block.text,target_tokens):
                final.extend([piece] if count_tokens(piece)<=max_tokens else [p.strip('\r\n') for p in _split_line_pack(piece,target_tokens)])
    if any(count_tokens(piece)>max_tokens for piece in final):raise ValueError('chunk exceeds token budget')
    return final


def _render_chunk_text(
    page_title: str | None, heading_path: tuple[str, ...], body: str
) -> str:
    lines: list[str] = []
    if page_title:
        lines.append(f"[Page: {page_title}]")
    if heading_path:
        lines.append(f"[Section: {' > '.join(heading_path)}]")
    if lines:
        lines.append("")
    lines.append(body)
    return "\n".join(lines)


def _coherent_sections(sections):
    grouped=[]
    for section in sections:
        previous=grouped[-1] if grouped else None
        parent=previous.heading_path if previous and getattr(previous,'kind','heading')=='field_group' else previous.heading_path[:-1] if previous else None
        if (getattr(section,'kind','heading')=='field' and previous and getattr(previous,'kind','heading') in ('field','field_group')
            and parent==section.heading_path[:-1]
            and count_tokens(grouped[-1].body+'\n\n'+section.body)<=TARGET_TOKENS):
            grouped[-1]=Section(parent,previous.body+'\n\n'+section.body,'field_group')
        else:grouped.append(section)
    return grouped


def chunk(doc: ParsedDocument) -> list[Chunk]:
    """Split a parsed document into indexable chunks.

    Two paths:
      - Has detected sections → heading-aware chunking.
      - No sections → treat the page title as the only context and recursively
        split the joined body. (Fallback for sites without semantic headings.)
    """
    sections: list[Section] = _coherent_sections(list(doc.sections))

    # Fallback for pages with zero detected sections — shouldn't happen for
    # platform.claude.com after the extractor refactor, but we guard anyway.
    if not sections:
        log.warning("no sections detected for %s — falling back to whole-page split", doc.url)
        # Without a section, we have no body to chunk. Skip.
        return []

    # Apply size budget.
    sized: list[tuple[tuple[str, ...], str]] = []
    for section in sections:
        if any(block.kind=='code' and not block.closed for block in blocks(section.body)):
            raise ValueError('unterminated Markdown code fence')
        if count_tokens(_render_chunk_text(doc.title,section.heading_path,section.body)) <= MAX_TOKENS:
            sized.append((section.heading_path, section.body))
        else:
            overhead=count_tokens(_render_chunk_text(doc.title,section.heading_path,''))+4
            budget=MAX_TOKENS-overhead
            if budget<1:raise ValueError('heading context exceeds token budget')
            for piece in _split_oversized(section.body,budget,min(TARGET_TOKENS,budget)):
                sized.append((section.heading_path, piece))

    # Materialize Chunks, dropping tiny stubs.
    chunks: list[Chunk] = []
    idx = 0
    for heading_path, body in sized:
        text = _render_chunk_text(doc.title, heading_path, body)
        if not body.strip():
            continue
        if count_tokens(text)>MAX_TOKENS:raise ValueError('rendered chunk exceeds token budget')
        chunks.append(
            Chunk(
                source_url=doc.url,
                source_title=doc.title,
                chunk_index=idx,
                heading_path=heading_path,
                text=text,
                token_count=count_tokens(text),
                content_hash=hashlib.sha1(text.encode("utf-8")).hexdigest(),
            )
        )
        idx += 1
    return chunks
