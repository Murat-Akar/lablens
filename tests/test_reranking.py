"""Offline reranker contract and benchmark tests; no downloads or provider calls."""
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock
import json
from contextlib import contextmanager

import numpy as np
import pytest

from lablens.reranking import CrossEncoder, RerankingRetriever, MODEL_SHA256, REVISION
from test_evaluation import corpus, case_data
from test_hybrid_retrieval import setup
from test_lexical_retrieval import ask, make_chunk
from lablens.evaluation import EvaluationCase


def prepare(corpus, scores=(0.1,-12.0,8.0), **kwargs):
    h,q,d,b = setup(corpus, **kwargs)
    encoder = Mock(config={"model":"test"})
    encoder.score.return_value = scores
    return RerankingRetriever(h,encoder),q,d,b,encoder


def test_reranks_exact_pool(corpus):
    r,q,d,b,e = prepare(corpus)
    final,pool = r.search_with_pool(q,2)
    assert [x.chunk.chunk_id for x in pool.hits] == ['b','a','c']
    assert [x.chunk.chunk_id for x in final.hits] == ['c','b']
    assert [x.rank for x in final.hits] == [1,2]
    assert final.hits[0].score == 8 and final.hits[0].rrf_rank == 3
    assert final.hits[0].rrf_score == pool.hits[2].score
    assert final.hits[0].chunk == pool.hits[2].chunk
    assert final.hits[0].bm25_rank == pool.hits[2].bm25_rank
    assert final.eligible_doc_ids == pool.eligible_doc_ids
    assert final.build_id == pool.build_id
    e.score.assert_called_once_with(q.question,[h.chunk.text for h in pool.hits])
    d.search.assert_called_once_with(q,top_k=15)
    b.search.assert_called_once_with(q,top_k=15)


def test_negative_logits_not_clipped(corpus):
    r,q,*_ = prepare(corpus,(-3.,-2.,-10.))
    assert [x.score for x in r.search(q).hits] == [-2,-3,-10]


def test_ties_preserve_rrf_order(corpus):
    r,q,*_ = prepare(corpus,(1.,1.,1.))
    assert [x.rrf_rank for x in r.search(q).hits] == [1,2,3]


def test_empty_scope_no_scoring(corpus):
    r,q,d,b,e = prepare(corpus,request=ask('review',as_of=date(2020,1,1)))
    final,pool = r.search_with_pool(q)
    assert not final.hits and not pool.hits and not final.eligible_doc_ids
    assert final.rerank_ms==0
    e.score.assert_not_called(); d.search.assert_not_called(); b.search.assert_not_called()


def test_empty_pool_no_scoring(corpus):
    r,q,d,b,e = prepare(corpus,dense_ids=(),bm25_ids=())
    assert not r.search(q).hits
    e.score.assert_not_called()


@pytest.mark.parametrize('scores',[(1,2), (1,2,3,4), (1,float('nan'),3), (1,2,float('inf'))])
def test_bad_scores_rejected(corpus,scores):
    r,q,*_ = prepare(corpus,scores)
    with pytest.raises(ValueError,match='score count or values'):
        r.search(q)


@pytest.mark.parametrize('value',[0,16,True,1.5])
def test_bad_top_k(corpus,value):
    r,q,d,b,e = prepare(corpus)
    with pytest.raises(ValueError,match='top_k'):
        r.search(q,value)
    e.score.assert_not_called(); d.search.assert_not_called()


@pytest.mark.parametrize('change',['identity','eligibility','duplicate','stale'])
def test_invalid_pool_rejected_before_scoring(corpus,change):
    r,q,d,b,e = prepare(corpus)
    pool = r.hybrid.search(q,15)
    if change=='identity': pool=pool.model_copy(update={'build_id':'bad'})
    elif change=='eligibility': pool=pool.model_copy(update={'eligible_doc_ids':('bad',)})
    elif change=='duplicate': pool=pool.model_copy(update={'hits':(pool.hits[0],pool.hits[0].model_copy(update={'rank':2}))})
    else:
        h=pool.hits[0]
        pool=pool.model_copy(update={'hits':(h.model_copy(update={'chunk':h.chunk.model_copy(update={'text':'bad'})}),)})
    r.hybrid.search=Mock(return_value=pool)
    with pytest.raises(ValueError,match='Invalid'):
        r.search(q)
    e.score.assert_not_called()


def test_model_failure_propagates(corpus):
    r,q,d,b,e=prepare(corpus)
    e.score.side_effect=RuntimeError('inference failed')
    with pytest.raises(RuntimeError,match='inference failed'):
        r.search(q)


def fake_encoder():
    e=CrossEncoder.__new__(CrossEncoder)
    e.tokenizer=Mock()
    e.tokenizer.encode_batch.side_effect=lambda pairs:[SimpleNamespace(ids=[101,102],attention_mask=[1,1],type_ids=[0,1]) for _ in pairs]
    e.input_names={'input_ids','attention_mask','token_type_ids'}
    e.session=Mock()
    e.session.run.side_effect=lambda outputs,feed:[np.zeros((len(feed['input_ids']),1),dtype=np.float32)]
    return e


def test_pair_encoding_and_batching():
    e=fake_encoder()
    passages=[f'passage {i}' for i in range(9)]
    assert e.score('question',passages)==[0.]*9
    assert e.session.run.call_count==3
    assert e.tokenizer.encode_batch.call_args_list[0].args[0]==[('question',p) for p in passages[:4]]
    for call in e.session.run.call_args_list:
        assert call.args[0]==['logits']
        assert all(v.dtype==np.int64 for v in call.args[1].values())


@pytest.mark.parametrize('logits',[np.array([1.]),np.array([[1.,2.]]),np.array([[np.nan]])])
def test_bad_model_output(logits):
    e=fake_encoder(); e.session.run.side_effect=None; e.session.run.return_value=[logits]
    with pytest.raises(ValueError,match='logits'):
        e.score('question',['passage'])


def test_empty_input():
    e=fake_encoder()
    assert e.score('question',[])==[]
    with pytest.raises(ValueError,match='Empty'):
        e.score('question',[' '])
    e.session.run.assert_not_called()


def test_benchmark_integration(corpus,case_data,tmp_path,monkeypatch):
    from lablens import retrieval_evaluation as ev, reranking as rr
    case=EvaluationCase.model_validate(case_data)
    r,q,d,b,e=prepare(corpus,(0.,10.),dense_ids=('a','b'),bm25_ids=('b','a'),request=case.request)
    doc=corpus.records['TEST-001']
    ch=make_chunk(doc,corpus.blocks[(doc.doc_id,'lines:1-1')].text,'b')
    r.chunks['b']=ch
    for branch in (d,b):
        result=branch.search.return_value
        branch.search.return_value=result.model_copy(update={'hits':tuple(hit.model_copy(update={'chunk':ch}) if hit.chunk.chunk_id=='b' else hit for hit in result.hits)})
    @contextmanager
    def session(**kwargs): yield r
    path=tmp_path/'development.jsonl'; path.write_text(case.model_dump_json()+'\n',encoding='utf-8')
    monkeypatch.setattr(ev,'DEVELOPMENT_EVAL_PATH',path)
    monkeypatch.setattr(ev,'EVAL_DIR',tmp_path)
    monkeypatch.setattr(ev.EvaluationCorpus,'load',lambda:corpus)
    monkeypatch.setattr(rr,'open_reranking_retriever',session)
    out=ev.run_benchmark('development',1,'fixed_v1','rerank')
    report=json.loads((out/'summary.json').read_text())
    row=json.loads((out/'results.jsonl').read_text())
    assert report['summary']['recall_at_k']==1
    assert report['candidate_pool']['summary']['recall_at_k']==1
    assert row['hits'][0]['rrf_rank']==2 and row['hits'][0]['score']==10
    assert row['candidate_hits'][0]['chunk_id']=='a'
    assert report['retrieval_config']['reranker']=={'model':'test'}
    assert report['mean_rerank_ms']>=0 and report['api_calls']==0
    assert len(REVISION)==40 and len(MODEL_SHA256)==64
