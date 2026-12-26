"""Document-family routing, not question-specific ranking exceptions."""
from urllib.parse import urlsplit
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field,model_validator

SDK_LANGUAGES=('python','typescript','java','go','ruby','php','csharp','cli')
SOURCE_FAMILIES={
    'mixed':'Guides and canonical API references together, excluding SDK mirrors. Use when the fact spans families or its location is uncertain.',
    'guide':'Pages outside /en/api/: conceptual guides, feature behavior, operational constraints, model capabilities and billing documentation.',
    'reference':'Canonical /en/api/ pages only, excluding SDK mirrors: HTTP methods, endpoint paths, request/response fields and protocol schemas. An API-related question need not belong here.',
    'sdk':'Language-specific /en/api/<language>/ SDK binding pages. Requires an explicitly indexed language; not a substitute for canonical protocol references.',
}


class SourceScope(BaseModel):
    model_config=ConfigDict(extra='forbid',frozen=True)
    kind: Literal['mixed','guide','reference','sdk']=Field(default='mixed',description='Restricts retrieval to a document family from available_source_scopes. Use mixed when source placement is uncertain, not a narrow family inferred from query wording.')
    language: Literal['python','typescript','java','go','ruby','php','csharp','cli'] | None=None

    @model_validator(mode='after')
    def language_scope(self):
        if (self.kind=='sdk')!=(self.language is not None):raise ValueError('SDK scope requires exactly one language')
        return self

    def includes(self,url):
        path=urlsplit(url).path
        api='/en/api/' in path
        language=path.split('/en/api/',1)[1].split('/',1)[0] if api else None
        if self.kind=='guide':return not api
        if self.kind=='reference':return api and language not in SDK_LANGUAGES
        if self.kind=='sdk':return api and language==self.language
        return language not in SDK_LANGUAGES

    def sql(self):
        if self.kind=='sdk':
            return ['(source_url LIKE %s OR source_url LIKE %s)'],[f'%/en/api/{self.language}/%',f'%/en/api/{self.language}']
        clauses=[];params=[]
        if self.kind in ('guide','reference'):
            clauses.append('source_url NOT LIKE %s' if self.kind=='guide' else 'source_url LIKE %s');params.append('%/en/api/%')
        if self.kind!='guide':
            for language in SDK_LANGUAGES:
                clauses.append('(source_url NOT LIKE %s AND source_url NOT LIKE %s)')
                params.extend([f'%/en/api/{language}/%',f'%/en/api/{language}'])
        return clauses,params
