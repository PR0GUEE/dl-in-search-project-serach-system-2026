"""Compare exact, IVF, PQ and IVF-PQ on the same vectors and queries."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from product_quantization import PQIndex
from data import DOMAINS, SEED, load_sample
from retrieval import IVF, DenseIndex
from search import ANN_TRAIN_SIZE, CACHE, ROOT, Models, document_vectors, parse_size

K = 10


def measure(label, search, queries, reference, index_bytes, rerank_store=0):
    search(queries[0])
    rankings, times, full_reads, code_reads = [], [], [], []
    for query in queries:
        start = perf_counter()
        ranked, full, codes = search(query)
        times.append((perf_counter() - start) * 1000)
        rankings.append(ranked)
        full_reads.append(full)
        code_reads.append(codes)
    recall = mean(len(set(truth).intersection(actual)) / len(truth)
                  for truth, actual in zip(reference or rankings, rankings, strict=True))
    return {
        'method': label, 'recall@10': recall, 'mean_full_vectors': mean(full_reads),
        'mean_codes': mean(code_reads), 'index_bytes': int(index_bytes),
        'rerank_vector_store_bytes': int(rerank_store), 'p50_ms': median(times),
    }, rankings


def benchmark(vectors, queries, args):
    count, dimension = vectors.shape
    dense = DenseIndex(vectors)
    nlist = args.nlist or round(count**0.5)
    training = min(args.train_size, count)
    if nlist > training or args.centers > training:
        raise ValueError(f'Число центроидов превышает обучающую выборку из {training} векторов.')
    print(f'{count:,} векторов. IVF: {nlist} ячеек, обучение на {training:,} векторах.', flush=True)
    ivf = IVF(vectors, nlist, SEED, train_size=training)
    probes = sorted({min(nprobe, nlist) for nprobe in args.nprobe})
    exact, reference = measure(
        'Exact', lambda q: (dense.search(q, K), count, 0), queries, None, vectors.nbytes,
    )
    rows = [exact]

    def ivf_search(query, nprobe):
        ranked, scanned = ivf.search(query, K, nprobe)
        return ranked, scanned, 0

    for nprobe in probes:
        row, _ = measure(f'IVF nprobe={nprobe}', lambda q: ivf_search(q, nprobe), queries, reference,
                         vectors.nbytes + ivf.index_bytes)
        rows.append(row)

    for parts in args.pq_parts:
        print(f'{count:,} векторов. Обучаем PQ, {parts} частей × {args.centers} центров.', flush=True)
        pq = PQIndex(vectors, parts, centers=args.centers, seed=SEED, train_size=training)

        def compressed(query, nprobe, rerank):
            candidates = ivf.candidates(query, nprobe) if nprobe is not None else None
            read = count if candidates is None else len(candidates)
            ranked = pq.search(query, args.rerank if rerank else K, candidates)
            if rerank:
                return dense.rerank(query, ranked, K), len(ranked), read
            return ranked, 0, read

        for nprobe in [None, *probes]:
            name = f'PQ-{parts}' if nprobe is None else f'IVF-PQ-{parts} nprobe={nprobe}'
            index_bytes = pq.index_bytes + (0 if nprobe is None else ivf.index_bytes)
            for rerank in (False, True):
                row, _ = measure(name + (' + rerank' if rerank else ''),
                                 lambda q: compressed(q, nprobe, rerank), queries, reference, index_bytes,
                                 vectors.nbytes if rerank else 0)
                rows.append(row)
    return {'size': count, 'dimension': dimension, 'queries': len(queries), 'nlist': nlist,
            'train_size': training, 'rows': rows}


def write_report(output, runs, args):
    output.mkdir(parents=True, exist_ok=True)
    config = {'seed': SEED, 'domain': args.domain if args.vectors is None else None,
              'vector_file': str(args.vectors) if args.vectors is not None else None,
              'pq_centers': args.centers, 'pq_parts': args.pq_parts, 'nprobe': args.nprobe,
              'exact_rerank_depth': args.rerank}
    (output / 'ann_compression.json').write_text(
        json.dumps({'config': config, 'runs': runs}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8',
    )
    lines = [
        '# Ускорение и сжатие поиска', '',
        f'Доля совпавших соседей считается относительно точного dense top-{K} для тех же векторов. '
        f'Для строк с пересчётом берём до {args.rerank} кандидатов по ADC и сортируем их по полным векторам.', '',
        'Размер индекса включает числовые массивы. Коды PQ занимают один байт на часть, дополнительно '
        'считаются кодовые книги. IVF добавляет центроиды и списки позиций. Отдельная колонка показывает полный '
        'набор исходных векторов для точного пересчёта. p50 измерен для готового запроса-вектора, '
        'включая пересчёт, где он есть.', '',
    ]
    for run in runs:
        lines += [
            f'## {run["size"]:,} документов'.replace(',', ' '), '',
            f'{run["queries"]} запросов, {run["nlist"]} ячеек IVF, {run["train_size"]} обучающих векторов.', '',
            '| Метод | Recall@10 | Полных векторов на запрос | Кодов на запрос | Индекс, МБ | Хранилище для пересчёта, МБ | p50, мс |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for row in run['rows']:
            lines.append(f'| {row["method"]} | {row["recall@10"]:.1%} | {row["mean_full_vectors"]:.0f} | '
                         f'{row["mean_codes"]:.0f} | {row["index_bytes"]/1e6:.3f} | '
                         f'{row["rerank_vector_store_bytes"]/1e6:.3f} | {row["p50_ms"]:.3f} |')
        lines.append('')
    (output / 'ann_compression.md').write_text('\n'.join(lines), encoding='utf-8')


def inputs(args):
    if args.vectors is not None:
        vectors = np.load(args.vectors, mmap_mode='r', allow_pickle=False)
        queries = np.load(args.query_vectors, allow_pickle=False)
        sizes = sorted({len(vectors) if size is None else size for size in args.sizes or [None]})
        if sizes[-1] > len(vectors):
            raise ValueError(f'В файле только {len(vectors)} векторов.')
        for size in sizes:
            yield vectors[:size], queries
        return
    requested = args.sizes or ([5000, 20000, None] if args.domain == 'wands' else [5000, 10000])
    largest = None if None in requested else max(requested)
    sample = load_sample(args.cache, largest, args.queries, offline=args.offline, domain=args.domain)
    models = Models(args.device, args.offline)
    vectors = document_vectors(sample.documents, models, args.cache)
    queries = models.encode(sample.queries.values())
    pos = {doc.id: index for index, doc in enumerate(sample.documents)}
    for size in sorted({len(vectors) if value is None else value for value in requested}):
        if size == len(vectors):
            yield vectors, queries
        else:
            small = load_sample(args.cache, size, args.queries, offline=args.offline, domain=args.domain)
            yield vectors[[pos[doc.id] for doc in small.documents]], queries


def main():
    parser = argparse.ArgumentParser(description='Сравнение Exact, IVF, PQ и IVF-PQ')
    parser.add_argument('--domain', choices=(*DOMAINS, 'all', 'wands'), default='stats')
    parser.add_argument('--sizes', nargs='+', type=parse_size)
    parser.add_argument('--queries', type=int, default=20)
    parser.add_argument('--vectors', type=Path, help='Матрица нормированных векторов документов в .npy')
    parser.add_argument('--query-vectors', type=Path, help='Матрица нормированных векторов запросов в .npy')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--nlist', type=int)
    parser.add_argument('--nprobe', type=int, nargs='+', default=[8, 16])
    parser.add_argument('--pq-parts', type=int, nargs='+', default=[8, 16])
    parser.add_argument('--centers', type=int, default=256)
    parser.add_argument('--rerank', type=int, default=100)
    parser.add_argument('--train-size', type=int, default=ANN_TRAIN_SIZE)
    args = parser.parse_args()
    if (args.vectors is None) != (args.query_vectors is None):
        parser.error('Передайте --vectors и --query-vectors вместе.')
    if args.rerank < K or min(args.nprobe) < 1 or min(args.pq_parts) < 1 or args.train_size < 1:
        parser.error(f'Для замера rerank должен быть хотя бы {K}, nprobe, pq-parts и train-size положительные.')
    if args.nlist is not None and args.nlist < 1:
        parser.error('nlist должен быть положительным.')
    runs = []
    for vectors, queries in inputs(args):
        if vectors.ndim != 2 or queries.ndim != 2 or len(vectors) < K or not len(queries) or vectors.shape[1] != queries.shape[1]:
            parser.error(f'Нужны две непустые матрицы одной ширины и хотя бы {K} документов.')
        runs.append(benchmark(vectors, queries, args))
    output = args.output or ROOT / 'results'
    if args.output is None and args.domain == 'wands' and args.vectors is None:
        output /= 'wands'
    write_report(output, runs, args)
    print(output / 'ann_compression.md')


if __name__ == '__main__':
    main()
