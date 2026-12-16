"""Reproduce the WANDS evaluation on the frozen set of unseen queries."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from data import SEED, load_sample, ordered_ids_digest
from evaluate import evaluate
from reproduce import K, METHODS, rank_queries
from search import (
    BI_MAX_LENGTH, BI_MODEL, BI_REVISION, CACHE, CANDIDATES, CROSS_MAX_LENGTH,
    CROSS_MODEL, CROSS_REVISION, NPROBE, ROOT, RRF_C, RERANK_DEPTH, Models, Search,
    document_vectors,
)
from wands import WANDS_REVISION


OUTPUT = ROOT / 'results' / 'wands' / 'holdout'
METRIC = f'ndcg@{K}'


def score_group(rankings, qrels):
    results = evaluate(rankings, qrels, SEED, K)
    coverage = {}
    for method, by_query in rankings.items():
        judged = retrieved = 0
        for qid, labels in qrels.items():
            top_docs = by_query[qid][:K]
            judged += sum(doc_id in labels for doc_id in top_docs)
            retrieved += len(top_docs)
        coverage[method] = {'judged': judged, 'retrieved': retrieved, 'fraction': judged / retrieved}
    differences = np.array([
        results['per_query']['final'][qid][METRIC] - results['per_query']['bm25'][qid][METRIC]
        for qid in sorted(qrels)
    ])
    rng = np.random.default_rng(SEED)
    bootstrap_samples = rng.choice(differences, size=(10_000, len(differences)), replace=True)
    ci = np.percentile(bootstrap_samples.mean(axis=1), [2.5, 97.5])
    return {
        'n_queries': len(qrels),
        'queries_without_positive_judgment': sum(not any(labels.values()) for labels in qrels.values()),
        'evaluation': results,
        'judged_at_10': coverage,
        'paired_delta_95pct_bootstrap_ci': ci.tolist(),
    }


def write_summary(path, groups):
    lines = [
        '# Отложенная оценка WANDS', '',
        'Поиск по всем 42 994 карточкам. Модели, параметры индексов и глубины каскада взяты из исходного прогона.',
        'В оценку вошли запросы из зафиксированного split.json. 20 запросов исходного прогона и запрос из демо исключены.',
        'Метки релевантности 0–2 взяты из WANDS. Без метки карточка даёт нулевой вклад в метрику. '
        'Judged@10 показывает долю карточек с опубликованной оценкой среди возвращённых.',
        '',
    ]
    headings = {
        'all': 'Все отложенные запросы',
        'numeric': 'Запросы с явным числовым условием',
        'other': 'Остальные запросы',
    }
    for name, result in groups.items():
        lines += [
            f"## {headings[name]} ({result['n_queries']})", '',
            '| Метод | nDCG@10 | MAP@10 | MRR@10 | Judged@10 |',
            '|---|---:|---:|---:|---:|',
        ]
        for method, label in METHODS.items():
            row = result['evaluation']['summary'][method]
            coverage = result['judged_at_10'][method]['fraction']
            lines.append(
                f"| {label} | {row[METRIC]:.4f} | {row['map@10']:.4f} | "
                f"{row['mrr@10']:.4f} | {coverage:.1%} |"
            )
        paired = result['evaluation']['paired']
        lower, upper = result['paired_delta_95pct_bootstrap_ci']
        lines += [
            '',
            f"Финал против BM25 по nDCG@10. Δ = {paired['delta']:+.4f}, "
            f"95 % парный bootstrap-интервал [{lower:+.4f}, {upper:+.4f}], "
            f"двусторонний парный перестановочный тест p = {paired['p_value']:.4f}.",
            f"Запросов без положительных меток в WANDS в этом срезе — "
            f"{result['queries_without_positive_judgment']}.",
            '',
        ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    split = json.loads((OUTPUT / 'split.json').read_text(encoding='utf-8'))
    full_sample = load_sample(args.cache, None, 480, offline=args.offline, domain='wands')
    test_ids = split['test_query_ids']
    numeric_ids = set(split['numeric_query_ids'])
    sample = replace(
        full_sample,
        queries={qid: full_sample.queries[qid] for qid in test_ids},
        qrels={qid: full_sample.qrels[qid] for qid in test_ids},
    )
    models = Models(offline=args.offline)
    vectors = document_vectors(sample.documents, models, args.cache)
    engine = Search(sample.documents, vectors, models)
    rankings, _ = rank_queries(sample, engine, models.encode(sample.queries.values()))

    slices = {
        'all': test_ids,
        'numeric': [qid for qid in test_ids if qid in numeric_ids],
        'other': [qid for qid in test_ids if qid not in numeric_ids],
    }
    groups = {
        name: score_group(rankings, {qid: sample.qrels[qid] for qid in qids})
        for name, qids in slices.items()
    }
    metadata = {
        'data_revision': WANDS_REVISION,
        'seed': SEED,
        'corpus_size': len(sample.documents),
        'corpus_ids_sha256': ordered_ids_digest(doc.id for doc in sample.documents),
        'settings': {
            'bi': BI_MODEL, 'bi_revision': BI_REVISION, 'bi_max_length': BI_MAX_LENGTH,
            'cross': CROSS_MODEL, 'cross_revision': CROSS_REVISION, 'cross_max_length': CROSS_MAX_LENGTH,
            'device': models.device, 'candidates': CANDIDATES, 'nprobe': NPROBE,
            'nlist': engine.nlist, 'rrf_c': RRF_C, 'rerank_depth': RERANK_DEPTH,
        },
        'split': split,
        'groups': groups,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    saved = {'queries': sample.queries, 'rankings': rankings}
    (args.output / 'rankings.json').write_text(json.dumps(saved, ensure_ascii=False) + '\n', encoding='utf-8')
    write_summary(args.output / 'summary.md', groups)


if __name__ == '__main__':
    main()
