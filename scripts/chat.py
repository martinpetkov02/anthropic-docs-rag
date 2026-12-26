"""Small chat adapter around the same grounded controller used by HTTP and CLI."""
from __future__ import annotations

import argparse
import logging
from uuid import UUID

from langchain_core.messages import AIMessage,HumanMessage

from app.agent import ask,final_answer,paired_history,pin_bundle
from app.retrieval import warmup


def _initial_history():
    return []


def _stream_turn(graph,history,step_count, *, retrieval_mode='vector',bundle=None):
    question=history[-1].content
    context=[{'role':message.type,'content':message.content} for message in history[-9:-1]
             if isinstance(message,(HumanMessage,AIMessage)) and isinstance(message.content,str)]
    final=ask(question,retrieval_mode=retrieval_mode,bundle_id=UUID(bundle['id']) if bundle else None,conversation=context)
    answer=final_answer(final)
    print('\nFinal answer:\n'+(answer or '[incomplete answer]'))
    return paired_history([*history,final['messages'][-1]]),step_count+final['step_count']


def _print_stats(history,step_count):
    counts={}
    for message in history:counts[type(message).__name__]=counts.get(type(message).__name__,0)+1
    print(f'  [history: {len(history)} messages — {counts}; steps so far: {step_count}]')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=('vector','graph','hybrid'),default='vector')
    parser.add_argument('--bundle',type=UUID)
    args=parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    bundle=pin_bundle(args.bundle)
    print('warming up retrieval…',flush=True);warmup()
    history=_initial_history();steps=0
    print('Anthropic-docs RAG — chat mode. Commands: /reset /stats /exit')
    while True:
        try:text=input('you> ').strip()
        except (EOFError,KeyboardInterrupt):return 0
        if not text:continue
        if text in ('/exit','/quit'):return 0
        if text=='/reset':history=_initial_history();steps=0;continue
        if text=='/stats':_print_stats(history,steps);continue
        if text.startswith('/'):
            print('  [unknown command; try /reset /stats /exit]');continue
        try:history,steps=_stream_turn(None,[*history,HumanMessage(text)],steps,retrieval_mode=args.mode,bundle=bundle)
        except KeyboardInterrupt:print('  [interrupted; history kept]')
        except Exception as error:print(f'  [turn failed: {type(error).__name__}]')


if __name__=='__main__':raise SystemExit(main())
