"""Deterministic offline BM25 and metadata-prefilter regression tests."""
import math
from datetime import date

import pytest
from pydantic import ValidationError

from lablens.chunking import Chunk, SourceSpan
from lablens.evaluation import EvaluationCase
from lablens.lexical_retrieval import BM25Hit, BM25Retriever, tokenize
from lablens.retrieval_evaluation import score_case
from lablens.schemas import AskRequest, DocumentRecord
from test_evaluation import corpus, case_data


def make_document(corpus, doc_id, **changes):
    record = corpus.records['TEST-001'].model_dump()
    return DocumentRecord.model_validate(record | dict(doc_id=doc_id, source_id=doc_id) | changes)


def make_chunk(doc, text, cid):
    return Chunk(chunk_id=cid, doc_id=doc.doc_id, source_sha256=doc.sha256,
                 parser_version='v1', strategy='fixed_v1', tokenizer_sha256='b'*64,
                 kind='text', page=None, text=text, token_count=1,
                 source_spans=(SourceSpan(block_id=f'{doc.doc_id}:lines:1-1', source_anchor='lines:1-1',
                                          section=None, page=None, start_char=0, end_char=len(text)),))


def retriever(docs, chunks):
    return BM25Retriever(docs, chunks, dict(strategy='fixed_v1', build_id='test-build',
                         documents=len(docs), chunks=len(chunks), tokenizer_sha256='b'*64))


def ask(question, **changes):
    return AskRequest.model_validate(dict(question=question, as_of=date(2026,11,28)) | changes)


@pytest.mark.parametrize('text,expected', [
    ('FORM-EQ-12', ('form-eq-12','form','eq','12')),
    ('sop–doc–001; Revision 2', ('sop-doc-001','sop','doc','001','revision','2')),
    ('Field: Café_5', ('field','café','5')),
    ('!?', ()),
])
def test_tokenizer(text, expected):
    assert tokenize(text) == expected


def test_score_formula(corpus):
    d = corpus.records['TEST-001']
    ch = make_chunk(d, 'review review policy', 'a')
    r = retriever([d], [ch]).search(ask('review'))
    # N=df=1, dl=avgdl=3, tf=2, k1=1.5.
    assert r.hits[0].score == pytest.approx(math.log1p(0.5/1.5)*2*2.5/(2+1.5))
    assert r.query_embedding_ms == 0


def test_exact_identifier_and_raw_score(corpus):
    d = corpus.records['TEST-001']
    a = make_chunk(d, 'FORM-EQ-12', 'a')
    b = make_chunk(d, 'FORM-EQ-08', 'b')
    r = retriever([d], [b,a]).search(ask('form-eq-12'))
    assert [h.chunk.chunk_id for h in r.hits] == ['a','b']
    assert r.hits[0].score > 1
    assert r.hits[0].score > r.hits[1].score


def test_query_repetition_does_not_change_score(corpus):
    d = corpus.records['TEST-001']; r = retriever([d],[make_chunk(d,'review policy','a')])
    assert r.search(ask('review')).hits == r.search(ask('review review')).hits


def test_no_match_and_punctuation(corpus):
    d = corpus.records['TEST-001']; r = retriever([d],[make_chunk(d,'review policy','a')])
    assert r.search(ask('zebra')).hits == ()
    assert r.search(ask('?!')).hits == ()


def test_common_term_is_positive_and_ties_stable(corpus):
    d = corpus.records['TEST-001']; r = retriever([d],[make_chunk(d,'review','b'),make_chunk(d,'review','a')])
    assert [h.chunk.chunk_id for h in r.search(ask('review')).hits] == ['a','b']
    assert r.search(ask('review'),1).hits[0].chunk.chunk_id == 'a'


def test_metadata_prefilter_and_statistics(corpus):
    d = corpus.records['TEST-001']
    draft = make_document(corpus,'DRAFT',status='draft',effective_from=None)
    hp = make_document(corpus,'HP',tenant_id='helixpoint')
    historical = make_document(corpus,'OLD',status='superseded',effective_from=date(2024,1,1),effective_to=date(2025,1,1))
    future = make_document(corpus,'FUTURE',effective_from=date(2027,1,1))
    a = make_chunk(d,'review policy','a')
    other_docs = [draft,hp,historical,future]
    other_chunks = [make_chunk(doc,'review '*100,doc.doc_id) for doc in other_docs]
    all_retriever = retriever([d]+other_docs,[a]+other_chunks)
    single = retriever([d],[a])
    req = ask('review')
    # Ineligible chunks affect neither ranking nor IDF/length statistics.
    assert all_retriever.search(req,1).hits == single.search(req,1).hits
    assert all_retriever.search(req).eligible_doc_ids == (d.doc_id,)
    assert [h.document.doc_id for h in all_retriever.search(ask('review',as_of=date(2024,12,31))).hits] == ['OLD']
    assert [h.document.doc_id for h in all_retriever.search(ask('review',as_of=date(2025,1,1))).hits] == [d.doc_id]
    assert [h.document.doc_id for h in all_retriever.search(ask('review',workspace='helixpoint')).hits] == ['HP']
    empty = all_retriever.search(ask('review',as_of=date(2020,1,1)))
    assert empty.hits == () and empty.eligible_doc_ids == () and empty.search_ms == 0


def test_external_selection(corpus):
    d = corpus.records['TEST-001']
    ext = [make_document(corpus, name, source_type='external',tenant_id=None,status='reference',
                         effective_from=None,canonical_url='https://example.org/source') for name in ['REF-A','REF-B']]
    r = retriever([d]+ext,[make_chunk(doc,'review',doc.doc_id) for doc in [d]+ext])
    result = r.search(ask('review',scope='external',reference_doc_id='REF-B'))
    assert result.eligible_doc_ids == ('REF-B',) and result.hits[0].document.doc_id == 'REF-B'
    assert not r.search(ask('review',scope='external',reference_doc_id='MISSING')).hits
    assert set(r.search(ask('review',scope='external')).eligible_doc_ids) == {'REF-A','REF-B'}


@pytest.mark.parametrize('top_k',[0,101,True,2.5])
def test_invalid_top_k(corpus,top_k):
    d = corpus.records['TEST-001']; r = retriever([d],[make_chunk(d,'review','a')])
    with pytest.raises(ValueError,match='top_k'):
        r.search(ask('review'),top_k)


def test_duplicate_or_stale_snapshot(corpus):
    d = corpus.records['TEST-001']; a = make_chunk(d,'review','a')
    with pytest.raises(ValueError,match='duplicate'):
        retriever([d],[a,a])
    with pytest.raises(ValueError,match='Incompatible'):
        retriever([d],[a.model_copy(update={'source_sha256':'c'*64})])


@pytest.mark.parametrize('score',[0,-1,float('inf'),float('nan')])
def test_invalid_raw_score(corpus,score):
    d = corpus.records['TEST-001']; ch = make_chunk(d,'review','a')
    with pytest.raises(ValidationError):
        BM25Hit(rank=1,score=score,document=d,chunk=ch)


def test_compatible_with_existing_gold_metrics(corpus,case_data):
    d = corpus.records['TEST-001']; case = EvaluationCase.model_validate(case_data)
    r = retriever([d],[make_chunk(d,corpus.blocks[(d.doc_id,'lines:1-1')].text,'a')])
    case = case.model_copy(update={'request':ask('review')})
    metrics = score_case(case,r.search(case.request),5)
    assert metrics['recall_at_k'] == 1 and metrics['reciprocal_rank'] == 1
