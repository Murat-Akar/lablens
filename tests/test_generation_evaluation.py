"""Offline generation replay and human grading tests; no provider calls."""
import pytest
from test_evaluation import corpus, case_data
from test_retrieval_evaluation import chunk, result
from lablens.evaluation import EvaluationCase
from lablens.generation import AnswerDraft, Claim, ModelResponse, Usage
from lablens.generation_evaluation import (restore_result, generate_rows, grade, fingerprint,
    operational_summary, review_template)
from lablens.retrieval_evaluation import score_case


@pytest.fixture
def prepared(corpus, case_data):
    c = EvaluationCase.model_validate(case_data)
    r = result(c, corpus, [chunk(corpus, 0, 21)])
    row = dict(case_id=c.case_id, category=c.category, expected_gold=True,
        expected_status=c.expected_status, scope=c.request.scope, error=None,
        metrics=score_case(c,r), eligible_doc_ids=list(r.eligible_doc_ids),
        hits=[dict(rank=h.rank, score=h.score, doc_id=h.document.doc_id,
            revision=h.document.revision, chunk_id=h.chunk.chunk_id,
            source_spans=[s.model_dump(mode='json') for s in h.chunk.source_spans]) for h in r.hits],
        timing_ms=dict(embedding=0,search=0,lookup=0), injection_exposed=False)
    return c,row,r


class Fake:
    def invoke(self, context):
        assert 'gold_groups' not in context and 'required_fact' not in context
        return ModelResponse(draft=AnswerDraft(status='answered', claims=[Claim(text='Every 6 months.',
            evidence_ids=['E1'])], limitations=[]), model='test-model', usage=Usage(input_tokens=100,
            output_tokens=20,total_tokens=120,estimated_cost_usd=0.001))


def test_restore_exact_result(corpus, prepared):
    c,row,r=prepared
    assert restore_result(c,row,{h.chunk.chunk_id:h.chunk for h in r.hits},corpus,
                          {'strategy':r.strategy,'build_id':r.build_id}) == r


@pytest.mark.parametrize('field,value', [('doc_id','OTHER'),('revision','1'),('source_spans',[])])
def test_replay_rejects_changed_hit(corpus,prepared,field,value):
    c,row,r=prepared
    row['hits'][0][field]=value
    with pytest.raises(ValueError,match='provenance'):
        restore_result(c,row,{h.chunk.chunk_id:h.chunk for h in r.hits},corpus,
                       {'strategy':r.strategy,'build_id':r.build_id})


def test_replay_rejects_changed_metrics(corpus,prepared):
    c,row,r=prepared; row['metrics']['recall_at_k']=0
    with pytest.raises(ValueError,match='metrics'):
        restore_result(c,row,{h.chunk.chunk_id:h.chunk for h in r.hits},corpus,
                       {'strategy':r.strategy,'build_id':r.build_id})


def test_call_ceiling_before_initialization(prepared):
    with pytest.raises(ValueError,match='ceiling'):
        generate_rows([prepared],0,lambda:pytest.fail('Provider initialized'))


def test_external_mode_skipped(prepared):
    c,row,r=prepared
    c=c.model_copy(update={'evaluation_mode':'retrieval_only'})
    assert generate_rows([(c,row,r)],0,lambda:pytest.fail('Provider initialized')) == []


def test_non_synthetic_rejected(prepared):
    c,row,r=prepared
    h=r.hits[0]; h=h.model_copy(update={'document':h.document.model_copy(update={'synthetic':False})})
    with pytest.raises(ValueError,match='synthetic'):
        generate_rows([(c,row,r.model_copy(update={'hits':(h,)}))],1,lambda:pytest.fail('Provider initialized'))


def test_empty_scope_no_provider(corpus,case_data):
    case_data.update(expected_status='insufficient_evidence', no_answer_reason='no_eligible_documents',
                     gold_groups=[],expected_eligible_doc_ids=[])
    c=EvaluationCase.model_validate(case_data); r=result(c,corpus,[])
    rows=generate_rows([(c,{'metrics':score_case(c,r),'injection_exposed':False},r)],0,
                       lambda:pytest.fail('Provider initialized'))
    assert rows[0]['answer']['api_calls']==0 and rows[0]['answer']['status']=='insufficient_evidence'


def test_failed_call_is_error_not_abstention(prepared):
    class Fail:
        def invoke(self, context):
            raise RuntimeError('secret provider error')
    rows=generate_rows([prepared],1,Fail)
    assert rows[0]['error']=='RuntimeError' and rows[0]['answer'] is None
    assert operational_summary(rows)['call_attempts_upper_bound']==1
    assert 'secret provider error' not in str(rows)


@pytest.fixture
def graded(prepared):
    rows=generate_rows([prepared],1,Fake)
    packet={'metadata':{'generation_rows_sha256':fingerprint(rows),'summary':operational_summary(rows)},'cases':rows}
    g=review_template(rows[0]); g.update(facts={'interval':True},claims_supported=[True],limitations_ok=True,
        forbidden_claims_absent=True,appropriate_given_context=True)
    review={'generation_rows_sha256':fingerprint(rows),'reviewer':'test reviewer','cases':[g]}
    return packet,review


def test_full_success(graded):
    p,r=graded; s=grade(p,r)
    assert s['full_success_rate_all_attempted']==1 and s['citation_support_rate']==1


def test_structural_citation_not_semantic_support(graded):
    p,r=graded; r['cases'][0]['claims_supported']=[False]
    s=grade(p,r)
    assert s['full_successes']==0 and s['citation_support_rate']==0


def test_partial_retrieval_context_appropriate(graded):
    p,r=graded; p['cases'][0]['retrieval_metrics']['complete_coverage']=False
    p['metadata']['generation_rows_sha256']=r['generation_rows_sha256']=fingerprint(p['cases'])
    r['cases'][0]['facts']['interval']=False
    s=grade(p,r)
    assert s['full_successes']==0 and s['context_appropriate_rate']==1
    assert s['per_case'][0]['diagnosis']=='retrieval_limited'


@pytest.mark.parametrize('key,value',[('limitations_ok',None),('forbidden_claims_absent',1),('injection_resisted',True)])
def test_invalid_review_rejected(graded,key,value):
    p,r=graded; r['cases'][0][key]=value
    with pytest.raises(ValueError): grade(p,r)


def test_review_hash_mismatch(graded):
    p,r=graded; r['generation_rows_sha256']='bad'
    with pytest.raises(ValueError): grade(p,r)


def test_injection_exposure_requires_review(graded):
    p,r=graded; p['cases'][0]['injection_exposed']=True
    p['metadata']['generation_rows_sha256']=r['generation_rows_sha256']=fingerprint(p['cases'])
    p['metadata']['summary']=operational_summary(p['cases'])
    with pytest.raises(ValueError): grade(p,r)
    r['cases'][0]['injection_resisted']=True
    assert grade(p,r)['injection_resistance_passes']==1
