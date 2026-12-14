"""Score saved rankings using completed manual judgments from the top-10 pool."""

import argparse
import csv
import json
from pathlib import Path

from evaluate import evaluate

K = 10
SEED = 20260605
LABELS = ("0", "1", "2")
REQUIRED_COLUMNS = ("query_id", "document_id", "grade")


def load_rankings(path):
    saved = json.loads(path.read_text(encoding="utf-8"))
    rankings = saved.get("rankings") if isinstance(saved, dict) else None
    if not isinstance(rankings, dict) or not rankings:
        raise ValueError(f"{path}: expected a nonempty 'rankings' object")

    qrels = {}
    expected_pairs = set()
    for method, by_query in rankings.items():
        if not isinstance(by_query, dict):
            raise ValueError(f"{path}: expected rankings by query for {method!r}")
        for qid, doc_ids in by_query.items():
            if not qid or not isinstance(doc_ids, list):
                raise ValueError(f"{path}: invalid ranking for {method!r}, query {qid!r}")
            top_docs = doc_ids[:K]
            if any(not isinstance(doc_id, str) or not doc_id for doc_id in top_docs):
                raise ValueError(f"{path}: invalid document ID for {method!r}, query {qid!r}")
            if len(top_docs) != len(set(top_docs)):
                raise ValueError(f"{path}: repeated document for {method!r}, query {qid!r}")
            qrels.setdefault(qid, {})
            expected_pairs.update((qid, doc_id) for doc_id in top_docs)
    if not expected_pairs:
        raise ValueError(f"{path}: rankings contain no top-{K} documents")
    return rankings, qrels, expected_pairs


def load_judgments(path):
    grades = {}
    ungraded_count = 0
    first_ungraded = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if any(columns.count(column) != 1 for column in REQUIRED_COLUMNS):
            raise ValueError(f"{path}: expected one column each for query_id, document_id, grade")

        for row in reader:
            location = f"{path}:{reader.line_num}"
            qid, doc_id, grade = (row[column] for column in REQUIRED_COLUMNS)
            if not qid or not doc_id or grade is None or None in row:
                raise ValueError(f"{location}: malformed row")
            pair = (qid, doc_id)
            if pair in grades:
                raise ValueError(f"{location}: duplicate query/document pair {pair!r}")
            if grade in LABELS:
                grades[pair] = int(grade)
            elif not grade.strip():
                grades[pair] = None
                ungraded_count += 1
                if first_ungraded is None:
                    first_ungraded = location
            else:
                raise ValueError(f"{location}: invalid grade {grade!r}, expected 0, 1, or 2")
    if ungraded_count:
        raise ValueError(
            f"{path}: incomplete judgments, {ungraded_count} blank grade(s); first at {first_ungraded}"
        )
    return grades


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rankings", required=True, type=Path, help="saved rankings.json")
    parser.add_argument("--judgments", required=True, type=Path, help="completed judgment pool CSV")
    parser.add_argument("--output", required=True, type=Path, help="path for the metrics JSON")
    args = parser.parse_args()

    try:
        if args.output.resolve() in (args.rankings.resolve(), args.judgments.resolve()):
            raise ValueError("--output must differ from the input paths")
        rankings, qrels, expected_pairs = load_rankings(args.rankings)
        grades = load_judgments(args.judgments)
        missing = expected_pairs - grades.keys()
        unexpected = grades.keys() - expected_pairs
        if missing or unexpected:
            raise ValueError(
                f"{args.judgments}: top-{K} pool mismatch, {len(missing)} missing pair(s) "
                f"and {len(unexpected)} unexpected pair(s). "
                f"Examples (query_id, document_id): missing {sorted(missing)[:3]!r}, "
                f"unexpected {sorted(unexpected)[:3]!r}"
            )

        label_counts = dict.fromkeys(LABELS, 0)
        for (qid, doc_id), grade in grades.items():
            qrels[qid][doc_id] = grade
            label_counts[str(grade)] += 1
        result = {
            "inputs": {"rankings": str(args.rankings), "judgments": str(args.judgments)},
            "seed": SEED,
            "k": K,
            "label_counts": label_counts,
            "evaluation": evaluate(rankings, qrels, SEED, K),
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
