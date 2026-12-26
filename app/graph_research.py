"""Read-only, coverage-matched graph ablations; not a serving reader."""
import math
import random
import re
from collections import Counter,defaultdict
from urllib.parse import urljoin,urlsplit,urlunsplit

from app.db import get_conn
from app.graph import READABLE_EXTRACTOR_VERSIONS,valid_relation_roles,entity_id,normalized_name
from app.graph_mentions import LINKER_VERSION
from app.graph_retrieval import EntityAliases,_mentions


METHODS = ('vector','lexical_vector','full_links','full_semantic','vector_links','vector_semantic','vector_doclinks','vector_shuffled_doclinks')
STOP = {'the','a','an','and','or','to','of','in','for','is','are','what','how','does','do','can','with','when','from','it','that','be','as','on','by','its','their','this','each'}


def tokens(text):
    return [word for word in re.findall(r'\w+',text.casefold()) if word not in STOP]


def fuse(left,right,limit=30):
    scores = defaultdict(float)
    for ranked in (left,right):
        seen = set()
        for rank,key in enumerate(ranked,1):
            if key not in seen:
                scores[key] += 1/(60+rank)
                seen.add(key)
    return sorted(scores,key=lambda key:(-scores[key],key))[:limit]


class ResearchIndex:
    def __init__(self,corpus_id,graph_id):
        self.corpus_id,self.graph_id = corpus_id,graph_id
        self.chunks = {}
        self.documents = defaultdict(set)
        self.postings = defaultdict(dict)
        self.lengths = {}
        self.mentions = defaultdict(set)
        self.edges = []
        with get_conn() as conn:
            rows = conn.execute('''SELECT chunk_key,source_url,source_title,heading_path,text,chunk_index,content_hash
                FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY source_url,chunk_index''',(corpus_id,)).fetchall()
            for key,url,title,path,text,index,h in rows:
                self.chunks[key] = {'key':key,'url':url,'title':title,'path':path,'text':text,'index':index,'hash':h}
                self.documents[url].add(key)
                counts = Counter(tokens(text))
                self.lengths[key] = sum(counts.values())
                for word,tf in counts.items():
                    self.postings[word][key] = tf
            self.entities = {identity:(name,kind) for identity,name,kind in conn.execute('SELECT entity_id,name,kind FROM rag_versions.entities WHERE graph_id=%s',(graph_id,))}
            raw_aliases = conn.execute('SELECT aliases FROM rag_versions.graphs WHERE id=%s',(graph_id,)).fetchone()[0]
            self.aliases = [EntityAliases.model_validate(row) for row in raw_aliases]
            for identity,key,h in conn.execute('SELECT entity_id,chunk_key,content_hash FROM rag_versions.mentions WHERE graph_id=%s AND corpus_id=%s AND linker_version=%s',(graph_id,corpus_id,LINKER_VERSION)):
                if self.chunks[key]['hash'] != h:
                    raise ValueError('stale research source link')
                self.mentions[identity].add(key)
            for rid,source,target,kind,sk,tk,key in conn.execute('''SELECT r.relation_id,r.source_id,r.target_id,r.kind,s.kind,t.kind,e.chunk_key
                FROM rag_versions.relations r JOIN rag_versions.entities s ON s.graph_id=r.graph_id AND s.entity_id=r.source_id
                JOIN rag_versions.entities t ON t.graph_id=r.graph_id AND t.entity_id=r.target_id
                JOIN rag_versions.evidence e ON e.graph_id=r.graph_id AND e.relation_id=r.relation_id
                JOIN rag_versions.extractions x ON x.graph_id=e.graph_id AND x.chunk_key=e.chunk_key
                WHERE r.graph_id=%s AND e.corpus_id=%s AND e.review_status='accepted' AND x.extractor_version=ANY(%s)
                ORDER BY r.relation_id,e.chunk_key''',(graph_id,corpus_id,list(READABLE_EXTRACTOR_VERSIONS))):
                if valid_relation_roles(kind,sk,tk):
                    self.edges.append((rid,source,target,key))
        self.average_length = sum(self.lengths.values())/len(self.lengths)
        self.doclinks = {url:set() for url in self.documents}
        self.external_or_unindexed_links = 0
        for chunk in self.chunks.values():
            for target in re.findall(r'\[[^\]]+\]\(([^)\s]+)(?:\s+[^)]*)?\)',chunk['text']):
                absolute = urlunsplit(urlsplit(urljoin(chunk['url'],target))._replace(fragment='')).rstrip('/')
                if absolute in self.documents and absolute != chunk['url']:
                    self.doclinks[chunk['url']].add(absolute)
                elif absolute not in self.documents:
                    self.external_or_unindexed_links += 1
        urls = sorted(self.documents)
        rng = random.Random(1130)
        best,best_count = None,math.inf
        for _ in range(64):
            shuffled = list(urls);rng.shuffle(shuffled)
            mapping = dict(zip(urls,shuffled))
            count = sum(mapping[target]==source for source,targets in self.doclinks.items() for target in targets)
            if count < best_count:
                best,best_count = mapping,count
        self.shuffled_doclinks = {url:{best[target] for target in targets} for url,targets in self.doclinks.items()}
        self.shuffle_self_edges = best_count

    def seeds(self,query):
        aliases = {entity_id(row) for row in self.aliases if any(_mentions(query,alias,ignore_case=True) for alias in row.aliases)}
        prelim = [(identity,name,kind) for identity,(name,kind) in self.entities.items() if kind!='value' and
                  (name.lower() in query.lower() or identity in aliases) and
                  (self.mentions[identity] or any(identity in edge[1:3] for edge in self.edges))]
        prelim.sort(key=lambda row:(-len(row[1]),row[1],row[0]))
        return [identity for identity,name,kind in prelim[:64] if identity in aliases or _mentions(query,name,ignore_case=kind in ('concept','service'))][:8]

    def lexical(self,query):
        extra = [row.name for row in self.aliases if any(_mentions(query,alias,ignore_case=True) for alias in row.aliases)]
        terms = set(tokens(query+' '+' '.join(extra)))
        scores = defaultdict(float)
        n = len(self.chunks)
        for term in terms:
            posting = self.postings.get(term,{})
            idf = math.log(1+(n-len(posting)+.5)/(len(posting)+.5))
            for key,tf in posting.items():
                scores[key] += idf*tf*2.2/(tf+1.2*(.25+.75*self.lengths[key]/self.average_length))
        return sorted(scores,key=lambda key:(-scores[key],key))[:30]

    def pools(self,query,global_order):
        seeds = self.seeds(query)
        links = set().union(*(self.mentions[seed] for seed in seeds)) if seeds else set()
        semantic = set(links)
        frontier,visited,seen_edges = set(seeds),set(seeds),set()
        traced = []
        for _ in range(2):
            remaining = 64-len(seen_edges)
            if not frontier or remaining<=0:
                break
            for node in frontier:
                semantic.update(self.mentions[node])
            edges = [edge for edge in self.edges if edge[1] in frontier or edge[2] in frontier][:remaining]
            next_frontier = set()
            for rid,source,target,key in edges:
                seen_edges.add((rid,key));semantic.add(key);traced.append(rid)
                for node in (source,target):
                    if node not in visited and self.entities[node][1]!='value':
                        next_frontier.add(node)
            visited.update(next_frontier);frontier=next_frontier
        pages = []
        for key in global_order:
            url = self.chunks[key]['url']
            if url not in pages:
                pages.append(url)
            if len(pages)==3:
                break
        doc_pool = set().union(*(self.documents[url] for url in pages))
        shuffled_pool = set(doc_pool)
        for url in pages:
            for neighbor in self.doclinks[url]:doc_pool.update(self.documents[neighbor])
            for neighbor in self.shuffled_doclinks[url]:shuffled_pool.update(self.documents[neighbor])
        return links,semantic,doc_pool,shuffled_pool,{'seed_entities':seeds,'semantic_edges':sorted(set(traced)),
            'semantic_only_chunks':sorted(semantic-links),'doc_seed_pages':pages,'links_pool':len(links),
            'semantic_pool':len(semantic),'doc_pool':len(doc_pool),'shuffled_pool':len(shuffled_pool)}

    def candidates(self,query,embedding):
        with get_conn() as conn:
            ranked = conn.execute('''SELECT chunk_key,embedding <=> %s FROM rag_versions.chunks WHERE corpus_id=%s
                ORDER BY embedding <=> %s,legacy_chunk_id NULLS LAST,chunk_key''',(embedding,self.corpus_id,embedding)).fetchall()
        order = [row[0] for row in ranked]
        distances = dict(ranked)
        links,semantic,docs,shuffled,trace = self.pools(query,order)
        select = lambda pool:[key for key in order if key in pool][:30]
        v,l,s,d,r = order[:30],select(links),select(semantic),select(docs),select(shuffled)
        candidates = {'vector':v,'lexical_vector':fuse(v,self.lexical(query)),'full_links':l,'full_semantic':s,
                      'vector_links':fuse(v,l),'vector_semantic':fuse(v,s),'vector_doclinks':fuse(v,d),
                      'vector_shuffled_doclinks':fuse(v,r)}
        return candidates,distances,trace
