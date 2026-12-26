"""Hash-bound source diagnostics, without editing or replacing source facts."""
import json
from hashlib import sha1
from pathlib import Path

from app.experiments import fingerprint


CATALOG = json.loads((Path(__file__).parent/'source_conflicts.json').read_text())
CATALOG_SHA256 = fingerprint(CATALOG)


def notes_for(chunks: list[dict]) -> list[dict]:
    present = {(chunk['source_url'],sha1(chunk['text'].encode()).hexdigest()) for chunk in chunks}
    return [{'id':entry['id'],'note':entry['note'],'catalog_sha256':CATALOG_SHA256}
            for entry in CATALOG['entries'] if any((source['source_url'],source['content_hash']) in present
                                                 for source in entry['sources'])]
