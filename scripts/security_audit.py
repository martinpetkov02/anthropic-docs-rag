"""Source/artifact secret-pattern checks; deliberately never reads credential files."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


PATTERNS = {
    'private_key':re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'provider_key':re.compile(r'\bsk-(?:ant-api\d+-)?[A-Za-z0-9_-]{32,}'),
    'gemini_key':re.compile(r'\bAIza[0-9A-Za-z_-]{35}\b'),
    'langfuse_key':re.compile(r'\bsk-lf-[A-Za-z0-9_-]{20,}\b'),
    'github_token':re.compile(r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{30,}'),
    'credential_url':re.compile(r'(?:postgres(?:ql)?|https?)://[^\s/:]+:(?!\$\{)[^\s/@]+@'),
}


def audit(root: Path, *, history: bool = False) -> dict:
    files = [root/name for name in ('README.md','pyproject.toml','uv.lock','Dockerfile','compose.yaml')]
    for directory in ('app','scripts','tests','docs','frontend/src','deploy','eval_runs','graph_runs','.github'):
        if (root/directory).exists():
            files.extend((root/directory).rglob('*'))
    findings = []
    scanned = 0
    for path in files:
        if not path.is_file() or '.env' in path.name or '__pycache__' in path.parts:
            continue
        if path.name != 'Dockerfile' and path.suffix not in ('.py','.md','.json','.jsonl','.sql','.toml','.yml','.yaml','.lock','.ts','.tsx','.css','.sh'):
            continue
        scanned += 1
        for number,line in enumerate(path.read_text(errors='replace').splitlines(),start=1):
            for category,pattern in PATTERNS.items():
                if pattern.search(line):
                    findings.append({'path':str(path.relative_to(root)),'line':number,'category':category})
    tracked = subprocess.run(['git','ls-files'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines()
    tracked_credentials = [
        name for name in tracked
        if (Path(name).name.startswith('.env') and Path(name).name != '.env.example')
        or Path(name).suffix in ('.pem', '.key')
        or name.startswith('.ssh/')
    ]
    history_findings,seen,commits = [],set(),[]
    if history:
        commits = subprocess.run(['git','rev-list','--all'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines()
        for commit in commits:
            tree = subprocess.run(['git','ls-tree','-r',commit],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines()
            for entry in tree:
                description,name = entry.split('\t',1)
                _,kind,blob = description.split()
                if kind != 'blob' or blob in seen or '.env' in Path(name).name or name.startswith(('.ssh/','.cf/')):
                    continue
                if not (name.startswith(('app/','scripts/','docs/','.github/','frontend/src/','deploy/','tests/')) or name in ('README.md','pyproject.toml','uv.lock','Dockerfile','compose.yaml')):
                    continue
                seen.add(blob)
                text = subprocess.run(['git','cat-file','blob',blob],cwd=root,capture_output=True,check=True).stdout.decode(errors='replace')
                for number,line in enumerate(text.splitlines(),start=1):
                    for category,pattern in PATTERNS.items():
                        if pattern.search(line):
                            history_findings.append({'commit':commit,'path':name,'line':number,'category':category})
    return {'files_scanned':scanned,'findings':findings,'tracked_credential_paths':tracked_credentials,
            'credential_file_contents_read':False,'history_rewritten':False,
            'history_findings':history_findings,'history_commits':len(commits),'history_blobs_scanned':len(seen),
            'full_git_history_scan':False,'scope':'explicit source/artifact paths; optional available history excludes credential files; pattern scan is not proof of absence'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--history',action='store_true')
    args = parser.parse_args()
    report = audit(Path(__file__).resolve().parents[1],history=args.history)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))
    return int(bool(report['findings'] or report['tracked_credential_paths'] or report['history_findings']))


if __name__ == '__main__':
    raise SystemExit(main())
