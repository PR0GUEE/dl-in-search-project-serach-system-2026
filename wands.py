"""Pinned Wayfair WANDS product search corpus and relevance judgments."""

import csv
import tempfile
from io import TextIOWrapper
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

WANDS_REVISION = '3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5'
WANDS_CONTENT_REVISION = 'wands-title-category-description-attributes-v1'
WANDS_DOCUMENT_COUNT = 42994
WANDS_ARCHIVE_URL = f'https://codeload.github.com/wayfair/WANDS/zip/{WANDS_REVISION}'
GRADES = {'Exact': 2, 'Partial': 1, 'Irrelevant': 0}


def _archive_path(cache: Path, offline: bool):
    path = cache / 'raw' / f'wands-{WANDS_REVISION}.zip'
    if path.is_file() and path.stat().st_size:
        return path
    if offline:
        raise FileNotFoundError(f'{path} отсутствует. Один раз запустите без --offline для загрузки WANDS.')

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with urlopen(WANDS_ARCHIVE_URL, timeout=60) as response, temporary.open('wb') as stream:
            copyfileobj(response, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _rows(archive, table):
    suffix = f'/dataset/{table}.csv'
    member = next(name for name in archive.namelist() if name.endswith(suffix))
    with TextIOWrapper(archive.open(member), encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def _product_text(row):
    categories = [part.strip() for part in row['category hierarchy'].split('/') if part.strip()]
    product_class = row['product_class'].strip()
    if product_class and product_class.casefold() not in {category.casefold() for category in categories}:
        categories.append(product_class)
    categories = list(dict.fromkeys(categories))

    description = row['product_description'].strip()
    attributes = {}
    for part in row['product_features'].split('|'):
        key, _, value = part.partition(':')
        key, value = key.strip(), value.strip()
        if key and value and value.casefold() not in {'n/a', 'not applicable'}:
            attributes[f'{key}: {value}'] = None

    sections = []
    if categories:
        sections.append(f"Category: {' / '.join(categories)}")
    if description:
        sections.append(description)
    if attributes:
        sections.append(f"Attributes: {'; '.join(attributes)}")
    return '\n'.join(sections)


def load_wands(cache: Path, size: int | None, query_count: int, seed: int, offline: bool, content: str):
    from data import Document, Sample

    if size is not None and not 1 <= size <= WANDS_DOCUMENT_COUNT:
        raise ValueError(f'Размер корпуса должен быть от 1 до {WANDS_DOCUMENT_COUNT}.')
    if content not in {'full', 'title'}:
        raise ValueError(f'Неизвестный режим индексирования WANDS: {content}.')

    # The pinned release uses consecutive product IDs starting at zero.
    # Separate random streams keep query choice independent of corpus size and sampling.
    product_seed, query_seed = np.random.SeedSequence(seed).spawn(2)
    selected_products = None
    if size is not None and size < WANDS_DOCUMENT_COUNT:
        selected_products = set(np.random.default_rng(product_seed).permutation(WANDS_DOCUMENT_COUNT)[:size])

    with ZipFile(_archive_path(cache, offline)) as archive:
        source_queries = {row['query_id']: row['query'].strip() for row in _rows(archive, 'query')}
        if not 1 <= query_count <= len(source_queries):
            raise ValueError(f'Число запросов должно быть от 1 до {len(source_queries)}.')
        query_ids = np.random.default_rng(query_seed).choice(
            sorted(source_queries, key=int), size=query_count, replace=False,
        )
        queries = {qid: source_queries[qid] for qid in sorted(query_ids.tolist(), key=int)}

        title_only = content == 'title'
        documents = {}
        for row in _rows(archive, 'product'):
            product_id = int(row['product_id'])
            if selected_products is not None and product_id not in selected_products:
                continue
            doc_id = f'wands/{product_id}'
            text = '' if title_only else _product_text(row)
            documents[product_id] = Document(doc_id, row['product_name'].strip(), text, title_only, 'wands')

        # A conflicting pair stays unjudged even if a later row repeats either grade.
        grades = {qid: {} for qid in queries}
        for row in _rows(archive, 'label'):
            qid = row['query_id']
            if qid not in grades:
                continue
            product_id = int(row['product_id'])
            if product_id not in documents:
                continue
            grade = GRADES[row['label']]
            if grades[qid].setdefault(product_id, grade) != grade:
                grades[qid][product_id] = None

    qrels = {
        qid: {documents[product_id].id: grade for product_id, grade in labels.items() if grade is not None}
        for qid, labels in grades.items()
    }
    return Sample(
        [documents[product_id] for product_id in sorted(documents)],
        queries,
        qrels,
        WANDS_DOCUMENT_COUNT,
        len(source_queries),
    )
