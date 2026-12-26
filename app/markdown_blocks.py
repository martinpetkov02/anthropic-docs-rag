"""Lossless Markdown block boundaries shared by extraction and chunking."""
import re
from dataclasses import dataclass


FENCE = re.compile(r'^\s*(`{3,}|~{3,})(.*)$')
TABLE_SEPARATOR = re.compile(r'^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$')


@dataclass(frozen=True)
class MarkdownBlock:
    kind: str
    text: str
    closed: bool = True


def fence_opening(line: str) -> str | None:
    match = FENCE.match(line.rstrip('\r\n'))
    return match.group(1) if match else None


def fence_closes(line: str, marker: str) -> bool:
    match = FENCE.match(line.rstrip('\r\n'))
    return bool(match and match.group(1)[0]==marker[0] and len(match.group(1))>=len(marker) and not match.group(2).strip())


def blocks(text: str) -> list[MarkdownBlock]:
    lines=text.splitlines(keepends=True);result=[];index=0
    while index<len(lines):
        start=index;marker=fence_opening(lines[index])
        if marker:
            index+=1
            while index<len(lines) and not fence_closes(lines[index],marker):index+=1
            closed=index<len(lines)
            if closed:index+=1
            result.append(MarkdownBlock('code',''.join(lines[start:index]),closed))
        elif index+1<len(lines) and TABLE_SEPARATOR.match(lines[index+1]) and '|' in lines[index]:
            index+=2
            while index<len(lines) and lines[index].strip() and '|' in lines[index] and not fence_opening(lines[index]):index+=1
            result.append(MarkdownBlock('table',''.join(lines[start:index])))
        else:
            index+=1
            while index<len(lines) and not fence_opening(lines[index]):
                if index+1<len(lines) and TABLE_SEPARATOR.match(lines[index+1]) and '|' in lines[index]:break
                index+=1
            result.append(MarkdownBlock('prose',''.join(lines[start:index])))
    return result
