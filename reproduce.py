"""Build the indexes and reproduce v0.1 results in one command."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median, mean
from time import perf_counter

import numpy as np

from data import CONTENT_REVISION, DATA_REVISION, QRELS_REVISION, SEED, load_sample, ordered_ids_digest
from evaluate import evaluate, write_pool
from retrieval import BM25, IVF, DenseIndex
from search import (
    BI_MAX_LENGTH, BI_MODEL, BI_REVISION, CACHE, CANDIDATES, CROSS_MAX_LENGTH,
    CROSS_MODEL, CROSS_REVISION, NPROBE, ROOT, RRF_C, RERANK_DEPTH, Models, Search,
    document_vectors,
)

K = 10
METHODS = {
    'bm25': 'BM25',
    'dense': 'Dense exact',
    'hybrid': 'BM25 + dense IVF + RRF',
    'final': 'Гибрид + cross-encoder',
    'final_exact': 'Финал, точный dense вместо IVF',
}


def rank_queries(sample, engine, query_vectors, *, progress=True):
    rankings = {name: {} for name in METHODS}
    candidates = {}
    ids = [doc.id for doc in sample.documents]
    for number, ((qid, query), vector) in enumerate(zip(sample.queries.items(), query_vectors, strict=True), 1):
        lexical, dense, approximate, _ = engine.candidates(query, vector, K)
        hybrid = engine.fuse(lexical, approximate, K)
        hybrid_exact = engine.fuse(lexical, dense, K)
        scores = {}
        current = {
            'bm25': lexical[:K], 'dense': dense[:K], 'hybrid': hybrid[:K],
            'final': engine.rerank(query, hybrid, K, scores),
            'final_exact': engine.rerank(query, hybrid_exact, K, scores),
        }
        for name, result in current.items():
            rankings[name][qid] = [ids[i] for i in result]
        candidates[qid] = {
            'bm25': [ids[i] for i in lexical],
            'dense_ivf': [ids[i] for i in approximate],
            'fusion': [ids[i] for i in hybrid],
        }
        if progress:
            print(f'Реранкинг запросов {number}/{len(sample.queries)}', flush=True)
    return rankings, candidates


def ann_benchmark(vectors, query_vectors, ivf=None):
    dense = DenseIndex(vectors)
    nlist = round(len(vectors) ** 0.5)
    if ivf is None:
        ivf = IVF(vectors, nlist, SEED)
    modes = sorted({min(probe, nlist) for probe in (4, 8, NPROBE, nlist)})
    # Warm up both call paths before recording single-query wall times.
    dense.search(query_vectors[0], K)
    ivf.search(query_vectors[0], K, min(NPROBE, nlist))
    exact, exact_times = [], []
    for query in query_vectors:
        start = perf_counter()
        exact.append(dense.search(query, K))
        exact_times.append((perf_counter() - start) * 1_000)
    rows = [{
        'method': 'exact', 'nprobe': None, 'recall@10': 1.0, 'scan_fraction': 1.0,
        'mean_scanned': len(vectors), 'vector_bytes': vectors.nbytes,
        'index_bytes': 0, 'p50_ms': median(exact_times),
    }]
    for nprobe in modes:
        recalls, scans, times = [], [], []
        for query, reference in zip(query_vectors, exact, strict=True):
            start = perf_counter()
            result, scanned = ivf.search(query, K, nprobe)
            times.append((perf_counter() - start) * 1_000)
            recalls.append(len(set(result).intersection(reference)) / len(reference))
            scans.append(scanned)
        rows.append({
            'method': 'ivf', 'nprobe': nprobe, 'recall@10': mean(recalls),
            'scan_fraction': mean(scans) / len(vectors), 'mean_scanned': mean(scans),
            'vector_bytes': vectors.nbytes, 'index_bytes': ivf.index_bytes,
            'p50_ms': median(times),
        })
    return {'size': len(vectors), 'nlist': nlist, 'rows': rows}


def escape_md(text):
    return ' '.join(text.split()).replace('|', '\\|').replace('[', '\\[').replace(']', '\\]')


def write_errors(path, sample, rankings, candidates, evaluation, *, wands=False):
    documents = {doc.id: doc for doc in sample.documents}
    final = rankings['final']
    worst = sorted(sample.queries, key=lambda qid: (evaluation['per_query']['final'][qid]['ndcg@10'], qid))
    scope = ('Проверяем попадание товаров с меткой Exact из WANDS. '
             'Часть найденных товаров может отсутствовать в исходной разметке.' if wands else
             'Проверяем попадание известных дубликатов из CQADupStack. '
             'Другие полезные результаты в бенчмарке могут быть без оценки.')
    lines = ['# Ошибки v0.1', '', scope, '']
    missed_queries = 0
    for qid in worst:
        missing = [docid for docid, grade in sorted(sample.qrels[qid].items())
                   if grade >= (2 if wands else 1) and docid not in final[qid]]
        if not missing:
            continue
        missed_queries += 1
        lines += [f'## {escape_md(sample.queries[qid])}', '',
                  f'Запрос `{qid}`. nDCG@10 = {evaluation["per_query"]["final"][qid]["ndcg@10"]:.3f}.', '',
                  'Первые три результата', '']
        for i, docid in enumerate(final[qid][:3], 1):
            doc = documents[docid]
            name = escape_md(doc.title)
            lines.append(f'{i}. {name} (`{doc.id}`)' if wands else f'{i}. [{name}]({doc.url})')
        lines += ['', 'Точные соответствия вне топ-10' if wands else 'Известные дубликаты вне топ-10', '']
        for docid in missing:
            doc = documents[docid]
            stages = candidates[qid]
            if docid in stages['fusion']:
                where = 'прошёл в реранкинг, оказался ниже десятого места'
            elif docid in stages['bm25'] or docid in stages['dense_ivf']:
                where = 'прошёл первый отбор, оказался за пределами списка для реранкинга после RRF'
            else:
                where = 'оказался за пределами кандидатов и BM25, и dense IVF'
            name = escape_md(doc.title)
            label = f'{name} (`{doc.id}`)' if wands else f'[{name}]({doc.url})'
            lines.append(f'- {label} — {where}.')
            if wands:
                break
        lines.append('')
        if missed_queries == 5:
            break
    if missed_queries < 5:
        target = 'точными соответствиями' if wands else 'дубликатами'
        lines += [f'Нашлось {missed_queries} запросов с пропущенными {target}.', '']
    path.write_text('\n'.join(lines), encoding='utf-8')


def write_summary(path, metrics, pool_size):
    count = len(metrics['query_ids'])
    size = metrics['corpus_size']
    assessment = metrics['evaluation']
    paired = assessment['paired']
    wands = metrics.get('domain') == 'wands'
    lines = [
        '# Поиск товаров Wayfair' if wands else '# Поиск Cross Validated · v0.1', '',
        f'Сравнение выполнено на {count} запросах и корпусе из {size:,} документов.'.replace(',', ' '),
    ]
    if wands:
        lines += [
            'В исходной разметке Wayfair оценки перечисленных пар преобразованы в 2 (Exact), 1 (Partial) и 0 (Irrelevant). '
            'Товары без оценки дают нулевой вклад в эту таблицу. На всех масштабах используются одни запросы, '
            'а подвыборки карточек вложены и выбраны независимо от оценок.', '',
            f'В объединённой выдаче размечено **{metrics["pool_judged"]} из {pool_size}** пар.', '',
        ]
    else:
        lines += [
            'Эталон релевантности — известные дубликаты CQADupStack. '
            'Их принудительно сохранили в обеих подвыборках. Это предварительная оценка на выборке.', '',
            f'Документов, для которых из-за пометки о дубликате индексируется только заголовок — {metrics["title_only_documents"]}.', '',
        ]
    lines += [
        '| Метод | nDCG@10 | MAP@10 | MRR@10 |', '|---|---:|---:|---:|',
    ]
    for method, name in METHODS.items():
        row = assessment['summary'][method]
        lines.append(f'| {name} | {row["ndcg@10"]:.4f} | {row["map@10"]:.4f} | {row["mrr@10"]:.4f} |')
    if wands:
        title_score = metrics['bm25_titles']['ndcg@10']
        full_score = assessment['summary']['bm25']['ndcg@10']
        lines += ['', f'Абляция полей карточки. BM25 только по названию даёт nDCG@10 **{title_score:.4f}**, '
                   f'по полной карточке — **{full_score:.4f}** на тех же товарах и запросах.']
    lines += [
        '', f'Финал против BM25 по nDCG@10. Δ = {paired["delta"]:+.4f}, '
        f'двусторонний парный перестановочный тест, p = {paired["p_value"]:.4f}.',
        '', 'Убрать реранкер — сравнить гибрид и финал. Заменить IVF на точный поиск — сравнить две строки финала.',
        '', '## Качество на разных размерах корпуса', '',
        '| Документов | BM25 nDCG@10 | Dense exact nDCG@10 | Финал nDCG@10 |',
        '|---:|---:|---:|---:|',
    ]
    for scale, scores in metrics['quality_by_size'].items():
        lines.append(f'| {scale} | {scores["bm25"]["ndcg@10"]:.4f} | {scores["dense"]["ndcg@10"]:.4f} | '
                     f'{scores["final"]["ndcg@10"]:.4f} |')
    lines += [
        '', '## IVF относительно точного dense', '',
        '| Документов | Поиск | Скан | Recall@10 | Векторы, Б | Индекс, Б | p50, мс |',
        '|---:|---|---:|---:|---:|---:|---:|',
    ]
    for benchmark in metrics['ann']:
        for row in benchmark['rows']:
            label = 'Exact' if row['method'] == 'exact' else f'IVF, nprobe={row["nprobe"]}'
            lines.append(f'| {benchmark["size"]} | {label} | {row["scan_fraction"]:.1%} | {row["recall@10"]:.3f} | '
                         f'{row["vector_bytes"]} | {row["index_bytes"]} | {row["p50_ms"]:.3f} |')
    lines += [
        '', 'p50 измерен для поиска по уже закодированным векторам. В IVF отдельно учтены центроиды и числовые '
        'списки позиций. В память здесь не включены BM25, тексты, модели, служебные объекты Python и временные массивы.',
        '', f'Число уникальных пар для разметки 0–2 в [judge_pool.csv](judge_pool.csv) — {pool_size}. '
        'Типичные промахи разобраны в [error_cases.md](error_cases.md).', '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Воспроизвести результаты поиска по Cross Validated или Wayfair')
    parser.add_argument('--domain', choices=['stats', 'wands'], default='stats')
    parser.add_argument('--sizes', nargs='+', type=int)
    parser.add_argument('--queries', type=int, default=20)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    wands = args.domain == 'wands'
    if wands:
        from data import WANDS_CONTENT_REVISION, WANDS_DOCUMENT_COUNT, WANDS_REVISION

        revision, qrels_revision, content_revision = WANDS_REVISION, WANDS_REVISION, WANDS_CONTENT_REVISION
        defaults = [5000, 20000, WANDS_DOCUMENT_COUNT]
    else:
        revision, qrels_revision, content_revision = DATA_REVISION, QRELS_REVISION, CONTENT_REVISION
        defaults = [5000, 10000]
    sizes = sorted(set(args.sizes or defaults))
    if not sizes or min(sizes) < K:
        parser.error(f'Для Recall@{K} размер каждого корпуса должен быть хотя бы {K}.')
    sample = load_sample(args.cache, sizes[-1], args.queries, offline=args.offline, domain=args.domain)
    models = Models(args.device, args.offline)
    vectors = document_vectors(sample.documents, models, args.cache)
    query_vectors = models.encode(sample.queries.values())
    output = args.output or ROOT / 'results'
    if args.output is None and wands:
        output /= 'wands'
    output.mkdir(parents=True, exist_ok=True)

    engine = Search(sample.documents, vectors, models)
    print(f'Строим IVF с {engine.nlist} ячейками.', flush=True)
    rankings, candidates = rank_queries(sample, engine, query_vectors)
    results = evaluate(rankings, sample.qrels, SEED, K)
    ann = []
    quality_by_size = {}
    position = {doc.id: i for i, doc in enumerate(sample.documents)}
    for size in sizes:
        print(f'Замеряем точный поиск и IVF на {size} документах.', flush=True)
        if size == sizes[-1]:
            ann.append(ann_benchmark(vectors, query_vectors, engine.ivf))
            quality_by_size[size] = results['summary']
        else:
            smaller = load_sample(args.cache, size, args.queries, offline=args.offline, domain=args.domain)
            subset = vectors[[position[doc.id] for doc in smaller.documents]]
            small_engine = Search(smaller.documents, subset, models)
            small_rankings, _ = rank_queries(smaller, small_engine, query_vectors, progress=False)
            quality_by_size[size] = evaluate(small_rankings, smaller.qrels, SEED, K)['summary']
            ann.append(ann_benchmark(subset, query_vectors, small_engine.ivf))
    data = {
        'seed': SEED, 'data_revision': revision, 'qrels_revision': qrels_revision,
        'content_revision': content_revision, 'title_only_documents': sum(doc.title_only for doc in sample.documents),
        'corpus_size': len(sample.documents), 'source_documents': sample.source_documents,
        'source_queries': sample.source_queries, 'query_ids': list(sample.queries),
        'corpus_ids_sha256': ordered_ids_digest(doc.id for doc in sample.documents),
        'versions': {name: version(name) for name in ('numpy', 'pyarrow', 'scikit-learn', 'sentence-transformers', 'torch')},
        'model_config': {
            'bi': BI_MODEL, 'bi_revision': BI_REVISION, 'bi_max_length': BI_MAX_LENGTH,
            'cross': CROSS_MODEL, 'cross_revision': CROSS_REVISION, 'cross_max_length': CROSS_MAX_LENGTH,
            'device': args.device, 'candidates': CANDIDATES, 'nprobe': NPROBE,
            'rrf_c': RRF_C, 'rerank_depth': RERANK_DEPTH,
        },
        'evaluation': results, 'ann': ann, 'quality_by_size': quality_by_size,
    }
    docmap = {doc.id: {'title': doc.title, 'text': doc.text, 'url': doc.url} for doc in sample.documents}
    write_pool(output / 'judge_pool.csv', rankings, sample.queries, docmap, sample.qrels, K)
    pool = {qid: {did for by_query in rankings.values() for did in by_query[qid][:K]} for qid in sample.queries}
    pool_size = sum(map(len, pool.values()))
    if wands:
        title_index = BM25(doc.title for doc in sample.documents)
        title_rankings = {
            qid: [sample.documents[i].id for i in title_index.search(query, K)]
            for qid, query in sample.queries.items()
        }
        data['domain'] = args.domain
        data['pool_judged'] = sum(len(pool[qid].intersection(sample.qrels[qid])) for qid in pool)
        data['bm25_titles'] = evaluate({'bm25': title_rankings}, sample.qrels, SEED, K)['summary']['bm25']
    (output / 'metrics.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'rankings.json').write_text(json.dumps({
        'queries': sample.queries, 'qrels': sample.qrels, 'rankings': rankings,
        'candidates': candidates,
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_errors(output / 'error_cases.md', sample, rankings, candidates, results, wands=wands)
    write_summary(output / 'summary.md', data, pool_size)
    print(output / 'summary.md', flush=True)


if __name__ == '__main__':
    main()
