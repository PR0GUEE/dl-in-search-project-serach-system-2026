"""Pinned search corpora and their published relevance labels."""

import csv
import hashlib
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq

from wands import WANDS_CONTENT_REVISION, WANDS_DOCUMENT_COUNT, WANDS_REVISION, load_wands

SEED = 20260605
DATA_REVISION = 'e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c'
QRELS_REVISION = '13595a9f221256a9a21e91c8b0fed3563382b6a7'
CONTENT_REVISION = 'title-without-duplicate-notice-v1'
DUPLICATE_NOTICE = re.compile(
    r'\b(?:possible duplicate\s*:|marked as (?:a )?duplicate|this question already has an answer)', re.IGNORECASE,
)
HF = 'https://huggingface.co/datasets/BeIR'
DOMAINS = (
    'android', 'english', 'gaming', 'gis', 'mathematica', 'physics',
    'programmers', 'stats', 'tex', 'unix', 'webmasters', 'wordpress',
)
SOURCES = {
    'corpus.parquet': f'{HF}/cqadupstack/resolve/{DATA_REVISION}/{{domain}}/corpus/corpus-00000-of-00001.parquet',
    'queries.parquet': f'{HF}/cqadupstack/resolve/{DATA_REVISION}/{{domain}}/queries/queries-00000-of-00001.parquet',
    'qrels.tsv': f'{HF}/cqadupstack-qrels/resolve/{QRELS_REVISION}/{{domain}}/test.tsv',
}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    title_only: bool = False
    domain: str = 'stats'

    @property
    def url(self):
        if self.domain == 'wands':
            return ''
        site = 'softwareengineering' if self.domain == 'programmers' else self.domain
        local_id = self.id.rsplit('/', 1)[-1]
        return f'https://{site}.stackexchange.com/questions/{local_id}'

    @property
    def content(self):
        return self.title if self.title_only else f'{self.title}\n{self.text}'


@dataclass(frozen=True)
class Sample:
    documents: list[Document]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    source_documents: int
    source_queries: int


def fetch(cache: Path, offline: bool, *, domain: str = 'stats'):
    raw = cache / 'raw'
    if domain != 'stats':
        raw = raw / domain
    raw.mkdir(parents=True, exist_ok=True)
    files = {name: raw / name for name in SOURCES}
    for name, path in files.items():
        if path.is_file() and path.stat().st_size:
            continue
        if offline:
            raise FileNotFoundError(f'{path} отсутствует. Один раз запустите без --offline для загрузки корпуса.')
        with tempfile.NamedTemporaryFile(dir=raw, delete=False) as temp:
            temporary = Path(temp.name)
            try:
                with urlopen(SOURCES[name].format(domain=domain), timeout=60) as response:
                    copyfileobj(response, temp)
                temp.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return files


def load_sample(
    cache: Path,
    size: int | None,
    query_count: int,
    seed: int = SEED,
    offline: bool = False,
    *,
    domain: str = 'stats',
    content: str = 'full',
):
    """Load a labeled evaluation sample from the requested corpus."""
    if domain == 'wands':
        return load_wands(cache, size, query_count, seed, offline, content)
    if content != 'full':
        raise ValueError('Режим индексации только по названию доступен для WANDS.')
    if domain != 'all' and domain not in DOMAINS:
        raise ValueError(f'Неизвестный домен CQADupStack: {domain}.')
    domains = DOMAINS if domain == 'all' else (domain,)
    files_by_domain = {name: fetch(cache, offline, domain=name) for name in domains}
    # Keep the original Cross Validated IDs for reuse of the v0.1 embedding cache.
    prefixes = {name: '' if domain == 'stats' else f'{name}/' for name in domains}

    document_ids = set()
    query_texts = {}
    qrels = {}
    source_documents = 0
    for name, files in files_by_domain.items():
        prefix = prefixes[name]
        ids = pq.read_table(files['corpus.parquet'], columns=['_id']).column(0).to_pylist()
        source_documents += len(ids)
        document_ids.update(prefix + did for did in ids)
        source_queries = pq.read_table(files['queries.parquet'], columns=['_id', 'text']).to_pylist()
        query_texts.update((prefix + row['_id'], row['text'].strip()) for row in source_queries)
        with files['qrels.tsv'].open(encoding='utf-8', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                qid = prefix + row['query-id']
                did = prefix + row['corpus-id']
                qrels.setdefault(qid, {})[did] = int(row['score'])

    if not 1 <= query_count <= len(qrels):
        raise ValueError(f'Число запросов должно быть от 1 до {len(qrels)}.')
    if size is not None and not 1 <= size <= len(document_ids):
        raise ValueError(f'Размер корпуса должен быть от 1 до {len(document_ids)}.')

    rng = np.random.default_rng(seed)
    query_ids = sorted(rng.choice(sorted(qrels), size=query_count, replace=False).tolist())
    labels = {qid: qrels[qid] for qid in query_ids}
    positives = {did for grades in labels.values() for did, grade in grades.items() if grade > 0}
    query_id_set = set(query_ids)
    if positives & query_id_set:
        raise ValueError('В выбранном наборе есть документ, который одновременно служит запросом и эталонным дубликатом.')
    if not positives <= document_ids:
        raise ValueError('В корпусе отсутствует эталонный дубликат для выбранного запроса.')

    document_ids.difference_update(query_id_set)
    if size is None:
        selected = document_ids
    else:
        if not len(positives) <= size <= len(document_ids):
            raise ValueError('Размер корпуса должен вмещать все известные дубликаты и исключать сами запросы.')
        # A single shuffled ordering of negatives gives nested samples.
        document_ids.difference_update(positives)
        rest = sorted(document_ids)
        rng.shuffle(rest)
        selected = positives.union(rest[:size - len(positives)])

    documents = []
    for name, files in files_by_domain.items():
        prefix = prefixes[name]
        corpus = pq.ParquetFile(files['corpus.parquet'])
        for batch in corpus.iter_batches(batch_size=4096, columns=['_id', 'title', 'text']):
            ids = batch.column('_id').to_pylist()
            rows = [index for index, did in enumerate(ids) if prefix + did in selected]
            if not rows:
                continue
            if len(rows) < batch.num_rows:
                batch = batch.take(rows)
            for row in batch.to_pylist():
                # Flattened duplicate notices can contain the query verbatim.
                title_only = bool(DUPLICATE_NOTICE.search(row['text']))
                body = '' if title_only else row['text']
                documents.append(Document(prefix + row['_id'], row['title'], body, title_only, name))
    # Ranking ties resolve by ID, independently of labels and Parquet layout.
    documents.sort(key=lambda doc: doc.id)
    queries = {qid: query_texts[qid] for qid in query_ids}
    return Sample(documents, queries, labels, source_documents, len(qrels))


def ordered_ids_digest(ids):
    return hashlib.sha256('\n'.join(ids).encode('utf-8')).hexdigest()
