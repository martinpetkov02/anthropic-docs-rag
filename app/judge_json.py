"""Narrow JSON syntax repair; never changes judge classifications or scores."""
import json
import re


def repair_apostrophe_escape(text: str) -> tuple[str,bool]:
    fence=re.fullmatch(r'(\s*```(?:json)?[ \t]*\r?\n)([\s\S]*?)(\r?\n```[ \t]*\s*)',text,re.I)
    if fence:
        repaired,changed=repair_apostrophe_escape(fence.group(2))
        return (fence.group(1)+repaired+fence.group(3),True) if changed else (text,False)
    try:
        json.loads(text)
        return text,False
    except json.JSONDecodeError:
        pass
    result = []
    inside = False
    index = 0
    while index < len(text):
        char = text[index]
        if char == '"':
            inside = not inside
            result.append(char)
        elif inside and char == '\\' and index+1 < len(text):
            following = text[index+1]
            if following == "'":
                result.append("'")
            else:
                result.extend((char,following))
            index += 1
        else:
            result.append(char)
        index += 1
    repaired = ''.join(result)
    json.loads(repaired)
    return repaired,repaired != text
