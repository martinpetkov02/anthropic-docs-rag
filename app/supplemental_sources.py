"""Local candidate-only, source-qualified excerpts missing from the sealed base corpus."""
import json
import re
from hashlib import sha1
from pathlib import Path

from app.experiments import fingerprint
from app.retrieval import RetrievedChunk


CATALOG=json.loads((Path(__file__).parent/'supplemental_sources.json').read_text())
CATALOG_SHA256=fingerprint(CATALOG)


def supplemental_chunks(query: str) -> list[RetrievedChunk]:
    if not (re.search(r'tokens?|count_tokens',query,re.I) and re.search(r'count',query,re.I)
            and re.search(r'endpoint|method|\bPOST\b|HTTP|count_tokens',query,re.I)):
        return []
    return [RetrievedChunk(e['source_url'],e['source_title'],('REST endpoint contract',),e['text'],2.0,0,
        chunk_key='supplemental:'+e['id'],content_hash=sha1(e['text'].encode()).hexdigest(),
        retrieval_paths=('verified_rest_supplement',)) for e in CATALOG['entries']]
