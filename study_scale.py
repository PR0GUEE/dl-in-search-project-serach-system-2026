"""Measure end-to-end search quality and latency on nested samples."""

import argparse
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from data import CONTENT_REVISION, DATA_REVISION, QRELS_REVISION, SEED, load_sample, ordered_ids_digest
from evaluate import evaluate
from search import (
    ANN_TRAIN_SIZE, BI_MAX_LENGTH, BI_MODEL, BI_REVISION, CACHE, CANDIDATES,
    CROSS_MAX_LENGTH, CROSS_MODEL, CROSS_REVISION, NPROBE, ROOT, RRF_C,
    RERANK_DEPTH, Models, Search, document_vectors,
)

SIZES = (5_000, 10_000)
QUERY_COUNT = 20
DOMAIN = 'stats'
K = 10
PQ_PARTS = 16
PQ_RERANK = 100
METHODS = (
    ('bm25', 'BM25', 'bm25', None),
    ('dense_exact', 'Dense exact', 'dense', 'exact'),
    ('hybrid_ivf', 'Hybrid IVF', 'hybrid', 'ivf'),
    ('final_ivf', 'Final IVF', 'final', 'ivf'),
    ('final_pq16', 'Final PQ-16', 'final', 'pq'),
    ('final_ivf_pq16', 'Final IVF-PQ-16', 'final', 'ivf-pq'),
)


def measure(sample, vectors, models):
    engine = Search(
        sample.documents, vectors, models, seed=SEED, nprobe=NPROBE,
        pq_parts=PQ_PARTS, pq_rerank=PQ_RERANK, train_size=ANN_TRAIN_SIZE,
    )
    ids = [doc.id for doc in sample.documents]
    timings = {}
    rankings = {}
    warmup_query = next(iter(sample.queries.values()))
    for method, label, mode, dense_index in METHODS:
        print(f'{len(ids):,} документов · {label}', flush=True)
        engine.dense_index = dense_index
        # Builds the required indexes and initializes the models outside the timed interval.
        engine.search(warmup_query, K, mode)
        by_query = rankings[method] = {}
        elapsed = timings[method] = {}
        for qid, query in sample.queries.items():
            start = perf_counter()
            positions = engine.search(query, K, mode)
            elapsed[qid] = (perf_counter() - start) * 1_000
            by_query[qid] = [ids[position] for position in positions]

    scores = evaluate(rankings, sample.qrels, SEED, K)['summary']
    rows = []
    for method, label, _, _ in METHODS:
        p50, p95 = np.percentile(list(timings[method].values()), [50, 95])
        rows.append({
            'method': method,
            'label': label,
            **scores[method],
            'p50_ms': float(p50),
            'p95_ms': float(p95),
        })
    return {
        'size': len(ids),
        'nlist': engine.nlist,
        'train_size': min(engine.train_size, len(ids)),
        'corpus_ids_sha256': ordered_ids_digest(ids),
        'rows': rows,
        'rankings': rankings,
        'latency_ms': timings,
    }


def hardware():
    info = {'system': platform.system(), 'release': platform.release(), 'machine': platform.machine()}
    if info['system'] == 'Darwin':
        try:
            profile = json.loads(subprocess.check_output(
                ['/usr/sbin/system_profiler', '-json', 'SPHardwareDataType'],
                stderr=subprocess.DEVNULL, timeout=5,
            ))['SPHardwareDataType'][0]
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
            return info
        info.update(chip=profile.get('chip_type'), cores=profile.get('number_processors'),
                    memory=profile.get('physical_memory'), macos=platform.mac_ver()[0])
    return info


def main():
    parser = argparse.ArgumentParser(description='Сквозной замер поиска на нескольких размерах корпуса')
    parser.add_argument('--domain', choices=['stats', 'wands'], default=DOMAIN)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()

    wands = args.domain == 'wands'
    if wands:
        from data import WANDS_CONTENT_REVISION, WANDS_DOCUMENT_COUNT, WANDS_REVISION

        sizes = (5_000, 20_000, WANDS_DOCUMENT_COUNT)
        revision, qrels_revision, content_revision = WANDS_REVISION, WANDS_REVISION, WANDS_CONTENT_REVISION
        relevance = 'published Wayfair WANDS relevance labels, mapped to 0–2'
    else:
        sizes = SIZES
        revision, qrels_revision, content_revision = DATA_REVISION, QRELS_REVISION, CONTENT_REVISION
        relevance = 'published CQADupStack duplicate qrels'
    samples = [load_sample(args.cache, size, QUERY_COUNT, offline=args.offline, domain=args.domain)
               for size in sizes]
    largest = samples[-1]
    models = Models(device='cpu', offline=args.offline)
    vectors = document_vectors(largest.documents, models, args.cache)
    position = {doc.id: index for index, doc in enumerate(largest.documents)}

    runs = []
    for sample in samples:
        subset = vectors if sample is largest else vectors[[position[doc.id] for doc in sample.documents]]
        runs.append(measure(sample, subset, models))

    config = {
        'domain': args.domain,
        'seed': SEED,
        'query_count': QUERY_COUNT,
        'k': K,
        'data_revision': revision,
        'qrels_revision': qrels_revision,
        'content_revision': content_revision,
        'relevance': relevance,
        'bi_model': BI_MODEL,
        'bi_revision': BI_REVISION,
        'bi_max_length': BI_MAX_LENGTH,
        'cross_model': CROSS_MODEL,
        'cross_revision': CROSS_REVISION,
        'cross_max_length': CROSS_MAX_LENGTH,
        'nprobe': NPROBE,
        'pq_parts': PQ_PARTS,
        'pq_exact_rerank': PQ_RERANK,
        'candidates': CANDIDATES,
        'rrf_c': RRF_C,
        'ce_rerank_depth': RERANK_DEPTH,
        'device': models.device,
        'hardware': hardware(),
        'versions': {name: version(name) for name in
                     ('numpy', 'pyarrow', 'scikit-learn', 'sentence-transformers', 'torch')},
        'latency': {
            'scope': 'one Search.search call per query and method, after warmup',
            'includes': 'query encoding, retrieval, rank fusion and CE as applicable',
            'excludes': 'model loading, document encoding, index construction and output formatting',
            'sample_size_per_row': QUERY_COUNT,
            'percentile_method': 'linear interpolation',
        },
    }
    data = {'config': config, 'query_ids': list(largest.queries), 'runs': runs}
    default_dir = ROOT / 'results' / 'wands' if wands else ROOT / 'results'
    output = args.output or default_dir / 'study_scale.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
