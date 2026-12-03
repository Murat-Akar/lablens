"""Offline rank fusion tests: no model, vector DB or hosted API."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lablens.evaluation import EvaluationCase
from lablens.hybrid_retrieval import HybridRetriever, hybrid_config
from lablens.lexical_retrieval import BM25Hit, BM25Result
from lablens.retrieval import RetrievalHit, RetrievalResult
from lablens.retrieval_evaluation import score_case
from test_evaluation import corpus, case_data
from test_lexical_retrieval import make_chunk, make_document, ask


def setup(corpus, dense_ids=('a','b'), bm25_ids=('b','c'), *, request=None, docs=None):
    d = corpus.records['TEST-001']
    docs = [d] if docs is None else docs
    chunks = {cid: make_chunk(d, 'review policy', cid) for cid in set(dense_ids+bm25_ids)}
    info = {'strategy':'fixed_v1','build_id':'build'}
    request = request or ask('review')
    base = dict(request=request, strategy='fixed_v1', build_id='build', eligible_doc_ids=(d.doc_id,),
                query_embedding_ms=1, search_ms=2, lookup_ms=3)
    dense = Mock(strategy='fixed_v1', info=info, documents=docs)
    bm25 = Mock(strategy='fixed_v1', info=info, documents=docs, chunks=chunks)
    dense.search.return_value = RetrievalResult(**base, hits=tuple(
        RetrievalHit(rank=i, score=0.9-i/100, document=d, chunk=chunks[c]) for i,c in enumerate(dense_ids,1)))
    bm25.search.return_value = BM25Result(**(base | {'query_embedding_ms':0}), hits=tuple(
        BM25Hit(rank=i, score=100-i, document=d, chunk=chunks[c]) for i,c in enumerate(bm25_ids,1)))
    return HybridRetriever(dense,bm25), request, dense, bm25


def test_fusion_formula_and_deduplication(corpus):
    h,q,d,b=setup(corpus)
    r=h.search(q)
    assert [x.chunk.chunk_id for x in r.hits]==['b','a','c']
    assert r.hits[0].score==pytest.approx(1/62+1/61)
    assert r.hits[0].dense_rank==2 and r.hits[0].bm25_rank==1
    assert r.hits[1].bm25_rank is None and r.hits[2].dense_rank is None
    assert (r.dense_count,r.bm25_count,r.union_count)==(2,2,3)
    d.search.assert_called_once_with(q,top_k=15)
    b.search.assert_called_once_with(q,top_k=15)
    assert r.query_embedding_ms==1 and r.lookup_ms==6


def test_raw_scores_do_not_affect_fusion(corpus):
    h,q,d,b=setup(corpus)
    first=h.search(q)
    x=b.search.return_value
    b.search.return_value=x.model_copy(update={'hits':tuple(y.model_copy(update={'score':y.score*1000}) for y in x.hits)})
    second=h.search(q)
    assert [(z.chunk.chunk_id,z.score) for z in first.hits]==[(z.chunk.chunk_id,z.score) for z in second.hits]


def test_stable_tie(corpus):
    h,q,_,_=setup(corpus,('z',),('a',))
    assert [x.chunk.chunk_id for x in h.search(q).hits]==['a','z']


def test_pool_and_final_limit(corpus):
    h,q,_,_=setup(corpus,tuple(f'd{i}' for i in range(15)),tuple(f'b{i}' for i in range(15)))
    pool=h.search(q,15); final=h.search(q,5)
    assert pool.union_count==30 and len(pool.hits)==15 and final.hits==pool.hits[:5]
    assert [x.rank for x in pool.hits]==list(range(1,16))


@pytest.mark.parametrize('ids',[((),('b',)),(('a',),()),((),())])
def test_empty_branch(corpus,ids):
    h,q,_,_=setup(corpus,*ids)
    assert len(h.search(q).hits)==sum(map(len,ids))


def test_empty_scope_skips_both_branches(corpus):
    h,q,d,b=setup(corpus,request=ask('review',as_of=date(2020,1,1)))
    r=h.search(q)
    assert not r.hits and not r.eligible_doc_ids and r.union_count==0 and r.fusion_ms==0
    d.search.assert_not_called(); b.search.assert_not_called()


@pytest.mark.parametrize('value',[0,16,True,2.5])
def test_invalid_top_k(corpus,value):
    h,q,d,b=setup(corpus)
    with pytest.raises(ValueError,match='top_k'):
        h.search(q,value)
    d.search.assert_not_called(); b.search.assert_not_called()


@pytest.mark.parametrize('field,value',[('strategy','heading_v1'),('build_id','bad'),('eligible_doc_ids',('WRONG',)),('request',ask('different'))])
def test_branch_identity_rejected(corpus,field,value):
    h,q,d,b=setup(corpus)
    b.search.return_value=b.search.return_value.model_copy(update={field:value})
    with pytest.raises(ValueError,match='identity or eligibility'):
        h.search(q)


@pytest.mark.parametrize('change',['duplicate','rank','stale','wrong_tenant','wrong_score'])
def test_invalid_hit_rejected(corpus,change):
    h,q,d,b=setup(corpus)
    r=d.search.return_value; hit=r.hits[0]
    if change=='duplicate': hits=(hit,hit.model_copy(update={'rank':2}))
    elif change=='rank': hits=(hit.model_copy(update={'rank':2}),)
    elif change=='stale': hits=(hit.model_copy(update={'chunk':hit.chunk.model_copy(update={'text':'changed'})}),)
    elif change=='wrong_tenant': hits=(hit.model_copy(update={'document':make_document(corpus,'HP',tenant_id='helixpoint')}),)
    else: hits=(hit.model_copy(update={'score':float('nan')}),)
    d.search.return_value=r.model_copy(update={'hits':hits})
    with pytest.raises(ValueError,match='ineligible'):
        h.search(q)


def test_incompatible_snapshots(corpus):
    _,_,d,b=setup(corpus)
    b.info={'strategy':'fixed_v1','build_id':'different'}
    with pytest.raises(ValueError,match='incompatible'):
        HybridRetriever(d,b)


def test_branch_error_not_hidden(corpus):
    h,q,d,b=setup(corpus)
    b.search.side_effect=RuntimeError('failure')
    with pytest.raises(RuntimeError,match='failure'):
        h.search(q)


def test_gold_metrics_unchanged(corpus,case_data):
    case=EvaluationCase.model_validate(case_data)
    h,q,d,b=setup(corpus,('a',),('a',),request=case.request)
    doc=corpus.records['TEST-001']
    ch=make_chunk(doc,corpus.blocks[(doc.doc_id,'lines:1-1')].text,'a')
    h.chunks['a']=ch
    for branch in (d,b):
        r=branch.search.return_value
        branch.search.return_value=r.model_copy(update={'hits':(r.hits[0].model_copy(update={'chunk':ch}),)})
    assert score_case(case,h.search(q),5)['recall_at_k']==1


def test_config_frozen():
    cfg=hybrid_config()
    assert cfg['rrf_constant']==60 and cfg['dense_top_k']==cfg['bm25_top_k']==cfg['fused_pool_k']==15
    assert cfg['branch_weights']=={'dense':1,'bm25':1}


def test_benchmark_records_pool_and_final_metrics(corpus,case_data,tmp_path,monkeypatch):
    import json
    from contextlib import contextmanager
    from lablens import retrieval_evaluation as ev, hybrid_retrieval as hy
    case=EvaluationCase.model_validate(case_data)
    h,q,d,b=setup(corpus,('a','b'),('b','a'),request=case.request)
    doc=corpus.records['TEST-001']
    ch=make_chunk(doc,corpus.blocks[(doc.doc_id,'lines:1-1')].text,'b')
    h.chunks['b']=ch
    for branch in (d,b):
        r=branch.search.return_value
        branch.search.return_value=r.model_copy(update={'hits':tuple(
            hit.model_copy(update={'chunk':ch}) if hit.chunk.chunk_id=='b' else hit for hit in r.hits)})
    @contextmanager
    def session(**kwargs):
        yield h
    path=tmp_path/'development.jsonl'; path.write_text(case.model_dump_json()+'\n',encoding='utf-8')
    monkeypatch.setattr(ev,'DEVELOPMENT_EVAL_PATH',path)
    monkeypatch.setattr(ev,'EVAL_DIR',tmp_path)
    monkeypatch.setattr(ev.EvaluationCorpus,'load',lambda:corpus)
    monkeypatch.setattr(hy,'open_hybrid_retriever',session)
    out=ev.run_benchmark('development',1,'fixed_v1','hybrid')
    report=json.loads((out/'summary.json').read_text())
    row=json.loads((out/'results.jsonl').read_text())
    # a and b tie; only b covers the gold passage. The pool has it, final top1 does not.
    assert report['summary']['recall_at_k']==0
    assert report['candidate_pool']['summary']['recall_at_k']==1
    assert report['candidate_pool']['top_k']==15 and report['api_calls']==0
    assert len(row['candidate_hits'])==2 and len(row['hits'])==1
    assert row['candidate_hits'][1]['chunk_id']=='b'
    d.search.assert_called_once_with(q,top_k=15)
    b.search.assert_called_once_with(q,top_k=15)
