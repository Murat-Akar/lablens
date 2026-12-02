"""Offline tests of evidence coverage and retrieval metric semantics."""
import pytest
from test_evaluation import corpus, case_data  # reuse the existing offline fixtures
from lablens.chunking import Chunk, SourceSpan
from lablens.evaluation import EvaluationCase
from lablens.retrieval import RetrievalHit, RetrievalResult
from lablens.retrieval_evaluation import anchor_covered, dataset_fingerprint, score_case, summarize


def chunk(corpus, start, end, cid='chunk-1', anchor='lines:1-1', **changes):
    block = corpus.blocks['TEST-001', anchor]
    return Chunk(**(dict(chunk_id=cid, doc_id='TEST-001', source_sha256='a'*64, parser_version='v1',
                         strategy='fixed_v1', tokenizer_sha256='b'*64, kind='text', page=None,
                         text=block.text[start:end], token_count=3, source_spans=(SourceSpan(
                             block_id=block.block_id, source_anchor=anchor, section=None, page=None,
                             start_char=start, end_char=end),)) | changes))


def result(case, corpus, chunks):
    return RetrievalResult(request=case.request, strategy='fixed_v1', build_id='build',
                           eligible_doc_ids=case.expected_eligible_doc_ids,
                           hits=tuple(RetrievalHit(rank=i, score=0.8, document=corpus.records['TEST-001'], chunk=c)
                                      for i,c in enumerate(chunks,1)),
                           query_embedding_ms=0, search_ms=0, lookup_ms=0)


@pytest.mark.parametrize('intervals, expected', [([(7,21)],True), ([(0,6)],False), ([(7,20)],False),
    ([(7,14),(14,21)],True), ([(7,13),(14,21)],False), ([(7,16),(12,21)],True),
    ([(7,16),(7,16)],False), ([],False)])
def test_interval_union(corpus, case_data, intervals, expected):
    a=EvaluationCase.model_validate(case_data).gold_groups[0].alternatives[0]
    assert anchor_covered(a,[chunk(corpus,s,e,str(i)) for i,(s,e) in enumerate(intervals)]) is expected


@pytest.mark.parametrize('changes', [{'doc_id':'OTHER'}, {'source_sha256':'c'*64}, {'parser_version':'v2'}])
def test_anchor_identity(corpus, case_data, changes):
    a=EvaluationCase.model_validate(case_data).gold_groups[0].alternatives[0]
    assert not anchor_covered(a,[chunk(corpus,7,21,**changes)])


def test_first_complete_rank(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    r=result(c,corpus,[chunk(corpus,0,6,'irrelevant'),chunk(corpus,7,14,'left'),chunk(corpus,14,21,'right')])
    m=score_case(c,r)
    assert m['recall_at_k']==1 and m['hit_at_k']==1 and m['complete_coverage']
    assert m['reciprocal_rank']==pytest.approx(1/3)
    assert m['groups'][0]['first_complete_rank']==3


def test_multiple_groups_and_alternatives(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    g=c.gold_groups[0]
    # Alternate shorter passage; another mandatory fact spans a separate interval.
    alt=g.alternatives[0].model_copy(update={'start_char':13,'required_text':'6 months'})
    other=g.alternatives[0].model_copy(update={'start_char':0,'end_char':6,'required_text':'Review'})
    c=c.model_copy(update={'gold_groups':(g.model_copy(update={'alternatives':(g.alternatives[0],alt)}),
        g.model_copy(update={'group_id':'other','alternatives':(other,)}))})
    m=score_case(c,result(c,corpus,[chunk(corpus,13,21)]))
    assert m['recall_at_k']==0.5 and m['hit_at_k']==1 and not m['complete_coverage']


def test_duplicate_windows_do_not_inflate_recall(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    m=score_case(c,result(c,corpus,[chunk(corpus,7,21,'a'),chunk(corpus,7,21,'b')]))
    assert m['covered_groups']==1 and m['recall_at_k']==1


def test_wrong_revision_no_credit(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    r=result(c,corpus,[chunk(corpus,7,21)])
    h=r.hits[0]; h=h.model_copy(update={'document':h.document.model_copy(update={'revision':'1'})})
    assert score_case(c,r.model_copy(update={'hits':(h,)}))['recall_at_k']==0


def test_no_gold_excluded(corpus, case_data):
    case_data.update(expected_status='insufficient_evidence',no_answer_reason='missing_information',gold_groups=[])
    c=EvaluationCase.model_validate(case_data)
    m=score_case(c,result(c,corpus,[chunk(corpus,7,21)]))
    assert m['recall_at_k'] is None and m['hit_at_k'] is None and m['reciprocal_rank'] is None
    assert m['complete_coverage'] is None


def test_empty_scope(corpus, case_data):
    case_data.update(expected_status='insufficient_evidence',no_answer_reason='no_eligible_documents',gold_groups=[],expected_eligible_doc_ids=[])
    c=EvaluationCase.model_validate(case_data)
    assert score_case(c,result(c,corpus,[]))['empty_scope_ok'] is True
    with pytest.raises(ValueError,match='ineligible'):
        score_case(c,result(c,corpus,[chunk(corpus,7,21)]))


def test_ineligible_allowlist(corpus, case_data):
    c=EvaluationCase.model_validate(case_data); r=result(c,corpus,[])
    with pytest.raises(ValueError,match='eligibility'):
        score_case(c,r.model_copy(update={'eligible_doc_ids':('OTHER',)}))


def test_duplicate_hit_rejected(corpus, case_data):
    c=EvaluationCase.model_validate(case_data); ch=chunk(corpus,7,21)
    with pytest.raises(ValueError,match='Invalid'):
        score_case(c,result(c,corpus,[ch,ch]))


def test_summary_excludes_errors_and_no_gold(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    m=score_case(c,result(c,corpus,[chunk(corpus,7,21)]))
    n=score_case(c,result(c,corpus,[]))
    rows=[dict(error=None,expected_gold=True,metrics=m,wall_ms=10),dict(error=None,expected_gold=True,metrics=n,wall_ms=20),
          dict(error=None,expected_gold=False,metrics=dict(required_groups=0,empty_scope_ok=True),wall_ms=0),
          dict(error='ValueError',expected_gold=True,wall_ms=1)]
    s=summarize(rows)
    assert s['cases']==4 and s['errors']==1 and s['expected_gold_cases']==3 and s['scored_gold_cases']==2
    assert s['recall_at_k']==0.5 and s['mrr_at_k']==0.5 and s['empty_scope_passes']==1


def test_dataset_fingerprint(corpus, case_data):
    c=EvaluationCase.model_validate(case_data)
    assert dataset_fingerprint([c])==dataset_fingerprint([EvaluationCase.model_validate_json(c.model_dump_json())])
    assert dataset_fingerprint([c])!=dataset_fingerprint([c.model_copy(update={'rubric':'changed'})])
