"""Explicit graph sealing/bundle management; does not change legacy API routing."""
from __future__ import annotations

import argparse
import json
from uuid import UUID

from app.serving_bundles import (
    activate_bundle, create_bundle, inspect_graph, resolve_active_bundle, resolve_bundle, seal_graph,
)


def main() -> None:
    parser = argparse.ArgumentParser(description='Inspect, seal and manage pinned graph bundles.')
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='Read a graph validation preview.')
    inspect.add_argument('--graph', type=UUID, required=True)
    seal = commands.add_parser('seal', help='Freeze an inspected draft, without granting quality approval.')
    seal.add_argument('--graph', type=UUID, required=True)
    seal.add_argument('--expected-revision', required=True)
    seal.add_argument('--expected-job-key', action='append', default=[])
    create = commands.add_parser('create', help='Register a bundle over a sealed graph; no activation.')
    create.add_argument('--name', required=True)
    create.add_argument('--graph', type=UUID, required=True)
    resolve = commands.add_parser('resolve', help='Read one registered or active bundle.')
    selector = resolve.add_mutually_exclusive_group(required=True)
    selector.add_argument('--bundle', type=UUID)
    selector.add_argument('--active-channel', choices=('experiment','serving'))
    activate = commands.add_parser('activate', help='Explicitly switch a channel; legacy API remains unchanged.')
    activate.add_argument('--bundle', type=UUID, required=True)
    activate.add_argument('--channel', choices=('experiment','serving'), default='serving')
    activate.add_argument('--expected-generation', type=int, required=True)
    activate.add_argument('--reason', required=True)
    activate.add_argument('--rollback', action='store_true')
    args = parser.parse_args()
    if args.command == 'inspect':
        result = inspect_graph(args.graph)
    elif args.command == 'seal':
        result = seal_graph(args.graph,expected_revision=args.expected_revision,expected_job_keys=args.expected_job_key)
    elif args.command == 'create':
        result = create_bundle(args.name,args.graph)
    elif args.command == 'resolve':
        result = resolve_bundle(args.bundle) if args.bundle else resolve_active_bundle(channel=args.active_channel)
    else:
        result = activate_bundle(args.bundle,expected_generation=args.expected_generation,reason=args.reason,
                                 channel=args.channel,rollback=args.rollback)
    if hasattr(result,'model_dump'):
        result = result.model_dump(mode='json')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
