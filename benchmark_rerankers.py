"""Compare MiniLM cross-encoders on the original WANDS dev queries."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from data import SEED, WANDS_CONTENT_REVISION, WANDS_REVISION, load_sample, ordered_ids_digest
from evaluate import evaluate
from search import (
    BI_MAX_LENGTH, BI_MODEL, BI_REVISION, CACHE, CANDIDATES, CROSS_MAX_LENGTH,
    CROSS_MODEL, CROSS_REVISION, RERANK_DEPTH, RRF_C, Models, Search, document_vectors,
)
from study_scale import K, QUERY_COUNT, hardware


RERANKERS = (
    ('L6', CROSS_MODEL, CROSS_REVISION),
    ('L4', 'cross-encoder/ms-marco-MiniLM-L-4-v2', '777b2f369bc1c2f850df8bd367ed1654bda4497b'),
    ('L2', 'cross-encoder/ms-marco-MiniLM-L-2-v2', '1b5cd67b15209f24824c50370e0397743aa9b787'),
)


class TimedModels(Models):
    def score_pairs(self, query, texts):
        start = perf_counter_ns()
        scores = super().score_pairs(query, texts)
        self.reranking_ms = (perf_counter_ns() - start) / 1e6
        return scores


def percentiles(timings):
    p50, p95 = np.percentile(list(timings.values()), [50, 95]).tolist()
    return {'p50_ms': p50, 'p95_ms': p95}


def measure(engine, sample, model_name, revision):
    from sentence_transformers import CrossEncoder
    from torch import float32
    from torch.nn import Identity

    model = engine.models.cross_encoder = CrossEncoder(
        model_name, revision=revision, device='cpu', max_length=CROSS_MAX_LENGTH,
        activation_fn=Identity(), local_files_only=engine.models.offline, token=False,
        backend='torch', model_kwargs={'use_safetensors': True, 'dtype': float32},
    )
    ids = [doc.id for doc in sample.documents]
    warmup_qid = next(iter(sample.queries))
    engine.search(sample.queries[warmup_qid], K, mode='final')
    timings, ce_timings, rankings = {}, {}, {}
    for qid, query in sample.queries.items():
        start = perf_counter_ns()
        positions = engine.search(query, K, mode='final')
        timings[qid] = (perf_counter_ns() - start) / 1e6
        ce_timings[qid] = engine.models.reranking_ms
        rankings[qid] = [ids[position] for position in positions]

    engine.models.cross_encoder = None
    scores = evaluate({'final': rankings}, sample.qrels, SEED, K)
    return {
        'model': {
            'name': model_name,
            'revision': revision,
            'layers': model.config.num_hidden_layers,
            'parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        },
        'warmup_query_id': warmup_qid,
        'end_to_end': percentiles(timings),
        'ce_only': percentiles(ce_timings),
        'quality': scores['summary']['final'],
        'latency_ms': timings,
        'ce_latency_ms': ce_timings,
        'quality_per_query': scores['per_query']['final'],
    }


def main():
    parser = argparse.ArgumentParser(description='Сравнение реранкеров MiniLM на dev-выборке WANDS')
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()

    import torch

    sample = load_sample(args.cache, None, QUERY_COUNT, seed=SEED, offline=args.offline, domain='wands')
    models = TimedModels(device='cpu', offline=args.offline)
    vectors = document_vectors(sample.documents, models, args.cache)
    engine = Search(sample.documents, vectors, models, seed=SEED, dense_index='ivf')
    engine.get_bm25()
    engine.get_ivf()

    settings = {
        'corpus_size': len(sample.documents),
        'corpus_ids_sha256': ordered_ids_digest(doc.id for doc in sample.documents),
        'data_revision': WANDS_REVISION,
        'content_revision': WANDS_CONTENT_REVISION,
        'seed': SEED,
        'query_count': QUERY_COUNT,
        'split': 'dev',
        'official_qrels': True,
        'hardware': hardware(),
        'versions': {name: version(name) for name in ('numpy', 'scikit-learn', 'sentence-transformers', 'torch')},
        'bi_model': BI_MODEL,
        'bi_revision': BI_REVISION,
        'bi_max_length': BI_MAX_LENGTH,
        'device': models.device,
        'torch_num_threads': torch.get_num_threads(),
        'torch_num_interop_threads': torch.get_num_interop_threads(),
        'nlist': engine.nlist,
        'nprobe': engine.nprobe,
        'ann_train_size': engine.train_size,
        'bm25_and_ivf_candidates': CANDIDATES,
        'rrf_c': RRF_C,
        'ce_rerank_depth': RERANK_DEPTH,
        'cross_max_length': CROSS_MAX_LENGTH,
        'cross_dtype': 'float32',
        'cross_backend': 'torch',
        'k': K,
        'model_order': [label for label, _, _ in RERANKERS],
        'measurement': 'one Search.search(final, k=10) per dev query after one warm-up per reranker',
        'percentile_method': 'linear interpolation',
    }
    runs = {}
    for label, name, revision in RERANKERS:
        print(f'{len(sample.documents):,} документов · {label}', flush=True)
        runs[label] = measure(engine, sample, name, revision)
    data = {'settings': settings, 'query_ids': list(sample.queries), 'runs': runs}
    output = args.output or args.cache / 'reranker_benchmark.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
