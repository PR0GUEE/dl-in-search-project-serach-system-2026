"""Search with BM25, dense retrieval and a neural reranker."""

import argparse
import tempfile
from pathlib import Path

import numpy as np

from data import CONTENT_REVISION, DATA_REVISION, SEED, load_sample, ordered_ids_digest
from retrieval import BM25, IVF, DenseIndex, rrf

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
BI_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
BI_REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
CROSS_MODEL = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
CROSS_REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
BI_MAX_LENGTH = 256
CROSS_MAX_LENGTH = 512
CANDIDATES = 100
RERANK_DEPTH = 20
NPROBE = 16
RRF_C = 60
ANN_TRAIN_SIZE = 20_000


def parse_size(value):
    if value == 'all':
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Используйте число или all.') from exc


class Models:
    def __init__(self, device='cpu', offline=False):
        self.device = device
        self.offline = offline
        self.bi_encoder = None
        self.cross_encoder = None

    def encode(self, texts, batch_size=32, progress=False):
        if self.bi_encoder is None:
            from sentence_transformers import SentenceTransformer

            self.bi_encoder = SentenceTransformer(
                BI_MODEL, revision=BI_REVISION, device=self.device,
                local_files_only=self.offline, token=False,
            )
            self.bi_encoder.max_seq_length = BI_MAX_LENGTH
        return self.bi_encoder.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=progress,
        ).astype(np.float32, copy=False)

    def score_pairs(self, query, texts):
        if not texts:
            return []
        if self.cross_encoder is None:
            from sentence_transformers import CrossEncoder
            from torch.nn import Identity

            self.cross_encoder = CrossEncoder(
                CROSS_MODEL, revision=CROSS_REVISION, device=self.device,
                max_length=CROSS_MAX_LENGTH, activation_fn=Identity(),
                local_files_only=self.offline, token=False,
            )
        scores = self.cross_encoder.predict(
            [(query, text) for text in texts], batch_size=32, show_progress_bar=False,
        )
        return np.asarray(scores).reshape(-1).tolist()


def document_vectors(documents, models, cache=CACHE):
    ordered_ids = ordered_ids_digest(doc.id for doc in documents)
    revision, content = DATA_REVISION, CONTENT_REVISION
    if documents[0].domain == 'wands':
        from data import WANDS_CONTENT_REVISION, WANDS_REVISION

        revision = WANDS_REVISION
        content = 'title-v1' if documents[0].title_only else WANDS_CONTENT_REVISION
    key = f'{revision[:8]}-{content}-{BI_REVISION[:8]}-{BI_MAX_LENGTH}-{models.device}-{ordered_ids[:20]}'
    path = cache / f'embeddings-{key}.npy'
    if path.exists():
        return np.load(path, mmap_mode='r', allow_pickle=False)
    print(f'Кодируем {len(documents)} документов.', flush=True)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        block_size = 4096
        vectors = None
        for start in range(0, len(documents), block_size):
            block = models.encode([doc.content for doc in documents[start:start + block_size]])
            if vectors is None:
                vectors = np.lib.format.open_memmap(
                    temporary, mode='w+', dtype=np.float32, shape=(len(documents), block.shape[1]),
                )
            vectors[start:start + len(block)] = block
            print(f'Эмбеддинги: {start + len(block)}/{len(documents)}', flush=True)
        vectors.flush()
        del vectors
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return np.load(path, mmap_mode='r', allow_pickle=False)


class Search:
    def __init__(self, documents, vectors=None, models=None, seed=SEED, nprobe=NPROBE, *,
                 dense_index=None, pq_parts=16, pq_rerank=100, train_size=ANN_TRAIN_SIZE):
        self.documents = documents
        self.models = models
        self.bm25 = None
        self.dense = DenseIndex(vectors) if vectors is not None else None
        self.nlist = round(len(documents) ** 0.5)
        self.nprobe = min(nprobe, self.nlist)
        self.seed = seed
        self.train_size = train_size
        self.dense_index = dense_index
        self.pq_parts = pq_parts
        self.pq_rerank = pq_rerank
        self.ivf = None
        self.pq = None

    def get_bm25(self):
        if self.bm25 is None:
            self.bm25 = BM25(doc.content for doc in self.documents)
        return self.bm25

    def get_ivf(self):
        if self.ivf is None:
            self.ivf = IVF(self.dense.vectors, nlist=self.nlist, seed=self.seed, train_size=self.train_size)
        return self.ivf

    def retrieve_dense(self, vector, k, method):
        if method == 'exact':
            return self.dense.search(vector, k)
        if method == 'ivf':
            return self.get_ivf().search(vector, k, self.nprobe)[0]
        if self.pq is None:
            from product_quantization import PQIndex

            self.pq = PQIndex(self.dense.vectors, parts=self.pq_parts, seed=self.seed, train_size=self.train_size)
        subset = self.get_ivf().candidates(vector, self.nprobe) if method == 'ivf-pq' else None
        shortlist = self.pq.search(vector, max(k, self.pq_rerank), candidates=subset)
        return self.dense.rerank(vector, shortlist, k) if self.pq_rerank else shortlist

    def candidates(self, query, vector, depth):
        count = max(CANDIDATES, depth)
        lexical = self.get_bm25().search(query, count)
        exact = self.dense.search(vector, count)
        approximate, scanned = self.get_ivf().search(vector, count, self.nprobe)
        return lexical, exact, approximate, scanned

    def fuse(self, lexical, dense, depth):
        return rrf([lexical, dense], max(RERANK_DEPTH, depth), c=RRF_C)

    def rerank(self, query, candidates, k, known_scores):
        unscored = [i for i in candidates if i not in known_scores]
        scores = self.models.score_pairs(query, [self.documents[i].content for i in unscored])
        known_scores.update(zip(unscored, scores, strict=True))
        return sorted(candidates, key=known_scores.__getitem__, reverse=True)[:k]

    def search(self, query, k, mode='final'):
        if mode == 'bm25':
            return self.get_bm25().search(query, k)
        vector = self.models.encode([query])[0]
        if mode == 'dense':
            return self.retrieve_dense(vector, k, self.dense_index or 'exact')
        count = max(CANDIDATES, k)
        lexical = self.get_bm25().search(query, count)
        approximate = self.retrieve_dense(vector, count, self.dense_index or 'ivf')
        fused = self.fuse(lexical, approximate, k)
        return fused[:k] if mode == 'hybrid' else self.rerank(query, fused, k, {})


def show_results(engine, query, top, mode):
    for rank, position in enumerate(engine.search(query, top, mode), start=1):
        doc = engine.documents[position]
        text = doc.text
        if doc.domain == 'wands' and text.startswith('Category: '):
            text = text.partition('\n')[2] or text
        excerpt = ' '.join(text.split())[:220].strip()
        print(f'{rank:>2}. {doc.title}\n    {doc.url or doc.id}')
        if excerpt:
            print(f'    {excerpt}')


def main():
    from data import DOMAINS

    parser = argparse.ArgumentParser(description='Поиск по Cross Validated или каталогу Wayfair')
    parser.add_argument('query', nargs='?', help='Свободный запрос на английском. Без запроса работает интерактивный режим.')
    parser.add_argument('--size', type=parse_size, default=10_000)
    parser.add_argument('--domain', choices=(*DOMAINS, 'all', 'wands'), default='stats')
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--queries', type=int, default=20, help='Размер benchmark-выборки, задающей состав корпуса')
    parser.add_argument('--mode', choices=['bm25', 'dense', 'hybrid', 'final'], default='final')
    parser.add_argument('--dense-index', choices=['exact', 'ivf', 'pq', 'ivf-pq'])
    parser.add_argument('--nprobe', type=int, default=NPROBE)
    parser.add_argument('--pq-parts', type=int, choices=[8, 16], default=16)
    parser.add_argument('--pq-rerank', type=int, default=100, help='0 оставляет порядок ADC')
    parser.add_argument('--train-size', type=int, default=ANN_TRAIN_SIZE)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.top <= 0:
        parser.error('--top должно быть положительным числом')
    if args.nprobe <= 0 or args.train_size <= 0 or args.pq_rerank < 0:
        parser.error('nprobe и train-size должны быть положительными, pq-rerank может быть нулём.')
    sample = load_sample(args.cache, args.size, args.queries, offline=args.offline, domain=args.domain)
    if args.mode == 'bm25':
        engine = Search(sample.documents)
    else:
        models = Models(args.device, args.offline)
        engine = Search(
            sample.documents, document_vectors(sample.documents, models, args.cache), models,
            dense_index=args.dense_index, nprobe=args.nprobe, pq_parts=args.pq_parts,
            pq_rerank=args.pq_rerank, train_size=args.train_size,
        )
    if args.query is not None:
        show_results(engine, args.query, args.top, args.mode)
        return
    print('Вводите запрос на английском. Пустая строка завершает поиск.')
    while True:
        try:
            query = input('\nПоиск> ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not query:
            return
        show_results(engine, query, args.top, args.mode)


if __name__ == '__main__':
    main()
