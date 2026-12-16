"""Measure numeric attribute promotion on a fixed BM25 pool for held-out WANDS queries."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from data import SEED, load_sample
from evaluate import _paired_test, evaluate
from retrieval import take_topk
from search import BI_MAX_LENGTH, BI_MODEL, BI_REVISION, CACHE, ROOT, Models, Search, document_vectors
from wands import WANDS_REVISION, _archive_path, _rows

QUERY_COUNT = 480
CANDIDATE_DEPTH = 20
K = 10
METRIC = f'ndcg@{K}'
OUTPUT = ROOT / 'results' / 'wands' / 'holdout' / 'attribute_probe.json'
ATTRIBUTE_PREFIX = 'Attributes: '
# WANDS keys usually concatenate words, e.g. overallwidth-sidetoside.
NUMERIC_KEY = re.compile(
    r'dimension|width|height|depth|length|diameter|thickness|size|weight|capacity|'
    r'clearance|distance|projection|volume|quantity|numberof|piecesincluded|'
    r'piecesper|voltage|wattage|amperage|lumen|flowrate|squarefeet|density',
    re.IGNORECASE,
)
NON_PRODUCT_KEY = re.compile(r'warranty|assembly|partnumber|modelnumber', re.IGNORECASE)
NUMERIC_VALUE = re.compile(r'[0-9]')


def attribute_pairs(row):
    # Match the pinned WANDS loader. The raw pipe delimiter preserves semicolons in values.
    pairs = {}
    for part in row['product_features'].split('|'):
        key, _, value = part.partition(':')
        key, value = key.strip(), value.strip()
        if key and value and value.casefold() not in {'n/a', 'not applicable'}:
            pairs[key, value] = None
    return list(pairs)


def promote(document, pairs):
    selected, remaining = [], []
    for key, value in pairs:
        if NUMERIC_KEY.search(key) and not NON_PRODUCT_KEY.search(key) and NUMERIC_VALUE.search(value):
            selected.append((key, value))
        else:
            remaining.append((key, value))
    if not selected:
        return document.content, []

    formatted = {(key, value): f'{key}: {value}' for key, value in pairs}
    suffix = ATTRIBUTE_PREFIX + '; '.join(formatted[pair] for pair in pairs)
    body = document.text.removesuffix(suffix)
    if body == document.text:
        raise ValueError(f'Attributes do not match the WANDS text for {document.id}')
    category = ''
    description = body
    if body.startswith('Category: '):
        category_line, separator, description = body.partition('\n')
        category = category_line + separator

    prefix = f'{document.title}\n{category}'
    # Keep one Attributes marker, on the trailing block if there is one.
    if not remaining:
        prefix += ATTRIBUTE_PREFIX
    promoted_start = len(prefix)
    promoted = prefix + '; '.join(formatted[pair] for pair in selected)
    if description:
        promoted += '\n' + description.removesuffix('\n')
    if remaining:
        promoted += '\n' + ATTRIBUTE_PREFIX + '; '.join(formatted[pair] for pair in remaining)

    original_start = len(document.content) - len(suffix) + len(ATTRIBUTE_PREFIX)
    spans = {}
    for pair in pairs:
        original_end = original_start + len(formatted[pair])
        spans[pair] = (original_start, original_end)
        original_start = original_end + 2
    moved = []
    for pair in selected:
        label = formatted[pair]
        promoted_end = promoted_start + len(label)
        moved.append((label, spans[pair], (promoted_start, promoted_end)))
        promoted_start = promoted_end + 2
    return promoted, moved


def visibility(full_offsets, visible_offsets, span):
    start, end = span
    covered = {(left, right) for left, right in full_offsets if left < end and start < right}
    visible = covered.intersection(visible_offsets)
    if covered and visible == covered:
        return 'full'
    return 'partial' if visible else 'absent'


def token_evidence(tokenizer, documents, positions, changes):
    evidence = {}
    for start in range(0, len(positions), 32):
        batch = positions[start:start + 32]
        texts = [text for i in batch for text in (documents[i].content, changes[i][0])]
        full = tokenizer(texts, return_offsets_mapping=True, truncation=False, verbose=False).offset_mapping
        visible = tokenizer(
            texts, return_offsets_mapping=True, truncation=True, max_length=BI_MAX_LENGTH,
        ).offset_mapping
        for offset, i in enumerate(batch):
            original, promoted = 2 * offset, 2 * offset + 1
            evidence[i] = {
                'original_tokens': len(full[original]),
                'promoted_tokens': len(full[promoted]),
                'pairs': [
                    {
                        'attribute': name,
                        'original': visibility(full[original], visible[original], old_span),
                        'promoted': visibility(full[promoted], visible[promoted], new_span),
                    }
                    for name, old_span, new_span in changes[i][1]
                ],
            }
    return evidence


def numeric_queries(split_path, sample):
    split = json.loads(split_path.read_text(encoding='utf-8'))
    ids = split['numeric_query_ids']
    if (
        not ids
        or len(ids) != len(set(ids))
        or not set(ids) <= set(split['test_query_ids']) & sample.queries.keys()
    ):
        raise ValueError('Numeric query IDs must be a nonempty unique subset of the WANDS held-out queries.')
    return {qid: sample.queries[qid] for qid in ids}


def run(sample, queries, cache, offline):
    documents = sample.documents
    bm25 = Search(documents).get_bm25()
    positions = {qid: bm25.search(query, CANDIDATE_DEPTH) for qid, query in queries.items()}
    unique_positions = sorted({i for pool in positions.values() for i in pool})
    by_product = {documents[i].id.removeprefix('wands/'): i for i in unique_positions}
    changes = {}
    with ZipFile(_archive_path(cache, offline)) as archive:
        for row in _rows(archive, 'product'):
            i = by_product.get(row['product_id'])
            if i is not None:
                text, moved = promote(documents[i], attribute_pairs(row))
                if text != documents[i].content:
                    changes[i] = (text, moved)

    models = Models(offline=offline)
    cached = document_vectors(documents, models, cache)
    query_vectors = models.encode(queries.values())
    changed_positions = sorted(changes)
    new_vectors = {}
    if changed_positions:
        embeddings = models.encode([changes[i][0] for i in changed_positions])
        new_vectors = dict(zip(changed_positions, embeddings, strict=True))
    evidence = token_evidence(models.bi_encoder.tokenizer, documents, changed_positions, changes)

    rankings = {'original': {}, 'promoted': {}}
    pools = {qid: [documents[i].id for i in pool] for qid, pool in positions.items()}
    qrels = {
        qid: {did: sample.qrels[qid][did] for did in pool if did in sample.qrels[qid]}
        for qid, pool in pools.items()
    }
    for (qid, pool), query_vector in zip(positions.items(), query_vectors, strict=True):
        doc_indices = np.asarray(pool, dtype=np.intp)
        vectors = {
            'original': cached[doc_indices],
            'promoted': np.asarray([new_vectors.get(i, cached[i]) for i in pool]),
        }
        for mode, matrix in vectors.items():
            scores = np.einsum('ij,j->i', matrix, query_vector, dtype=np.float64) if pool else []
            rankings[mode][qid] = [documents[i].id for i in take_topk(scores, doc_indices, len(pool))]

    scores = evaluate(rankings, qrels, SEED, K)
    paired = _paired_test(
        scores['per_query']['promoted'], scores['per_query']['original'], queries, METRIC, SEED,
    )
    per_query = {}
    for qid, query in queries.items():
        original_ranks = {did: rank for rank, did in enumerate(rankings['original'][qid], 1)}
        promoted_ranks = {did: rank for rank, did in enumerate(rankings['promoted'][qid], 1)}
        candidates = []
        for rank, i in enumerate(positions[qid], 1):
            document = documents[i]
            candidates.append({
                'document_id': document.id,
                'title': document.title,
                'grade': qrels[qid].get(document.id),
                'bm25_rank': rank,
                'original_rank': original_ranks[document.id],
                'promoted_rank': promoted_ranks[document.id],
                'representation_changed': i in changes,
            })
        original = scores['per_query']['original'][qid][METRIC]
        promoted = scores['per_query']['promoted'][qid][METRIC]
        per_query[qid] = {
            'query': query,
            'candidate_count': len(pools[qid]),
            'judged_candidate_count': len(qrels[qid]),
            'known_relevant_candidate_count': sum(grade > 0 for grade in qrels[qid].values()),
            'known_relevant_corpus_count': sum(grade > 0 for grade in sample.qrels[qid].values()),
            'original_ndcg@10': original,
            'promoted_ndcg@10': promoted,
            'delta_ndcg@10': promoted - original,
            'candidates': candidates,
        }

    transitions = Counter(
        f"{pair['original']} -> {pair['promoted']}"
        for doc in evidence.values() for pair in doc['pairs']
    )
    return {
        'method': {
            'scope': 'Candidate-pool reranking diagnostic for numeric held-out queries',
            'model': BI_MODEL,
            'model_revision': BI_REVISION,
            'wands_revision': WANDS_REVISION,
            'max_sequence_length_including_special_tokens': BI_MAX_LENGTH,
            'candidate_depth': CANDIDATE_DEPTH,
            'candidate_generator': 'BM25 over original full text for both modes',
            'reranking': 'cosine between normalized MiniLM embeddings with document ID tie-break',
            'numeric_key_regex_case_insensitive': NUMERIC_KEY.pattern,
            'excluded_key_regex_case_insensitive': NON_PRODUCT_KEY.pattern,
            'numeric_value_regex': NUMERIC_VALUE.pattern,
            'promotion_order': 'selected pairs in their original order, after title and category, before description',
            'qrels': 'Official WANDS grades restricted to each BM25 pool for nDCG ideal. Unknowns contribute zero.',
            'visibility': (
                'Tokenizer offset intersection for each entire key/value pair. Full means every overlapping '
                'token survived the actual 256-token truncation including special tokens.'
            ),
        },
        'coverage': {
            'queries': len(queries),
            'candidate_pairs': sum(len(pool) for pool in pools.values()),
            'judged_candidate_pairs': sum(len(grades) for grades in qrels.values()),
            'known_relevant_candidate_pairs': sum(
                row['known_relevant_candidate_count'] for row in per_query.values()
            ),
            'known_relevant_corpus_pairs': sum(row['known_relevant_corpus_count'] for row in per_query.values()),
            'queries_without_known_relevant_candidates': [
                qid for qid, row in per_query.items() if not row['known_relevant_candidate_count']
            ],
            'unique_candidates': len(unique_positions),
            'changed_unique_candidates': len(changes),
        },
        'ndcg@10': {mode: metrics[METRIC] for mode, metrics in scores['summary'].items()},
        'paired': paired,
        'per_query': per_query,
        'examples': examples(per_query),
        'attribute_visibility': {
            'pair_transitions': dict(sorted(transitions.items())),
            'documents': {documents[i].id: item for i, item in evidence.items()},
        },
    }


def examples(per_query):
    def item(qid):
        row = per_query[qid]
        changed_ranks = [
            candidate for candidate in row['candidates']
            if candidate['grade'] is not None and candidate['original_rank'] != candidate['promoted_rank']
        ]
        changed_ranks.sort(key=lambda c: (-c['grade'], min(c['original_rank'], c['promoted_rank'])))
        return {
            'query_id': qid,
            'query': row['query'],
            'delta_ndcg@10': row['delta_ndcg@10'],
            'judged_candidates_with_rank_changes': changed_ranks[:4],
        }

    ranked = sorted(per_query, key=lambda qid: (per_query[qid]['delta_ndcg@10'], qid))
    gains = [qid for qid in reversed(ranked) if per_query[qid]['delta_ndcg@10'] > 0]
    losses = [qid for qid in ranked if per_query[qid]['delta_ndcg@10'] < 0]
    return {'largest_gains': [item(qid) for qid in gains[:2]], 'largest_losses': [item(qid) for qid in losses[:2]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    sample = load_sample(args.cache, None, QUERY_COUNT, offline=args.offline, domain='wands', content='full')
    report = run(sample, numeric_queries(args.split, sample), args.cache, args.offline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
