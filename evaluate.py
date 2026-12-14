"""Compute ranked retrieval metrics and export documents for judgment."""

import csv
import math
import random


def _dcg(grades):
    return math.fsum(
        (2**grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(grades, start=1)
    )


def _query_metrics(doc_ids, judgments, ideal_dcg, ap_denominator, k):
    grades = [judgments.get(doc_id, 0) for doc_id in doc_ids[:k]]
    precision_sum = 0.0
    hits = 0
    reciprocal_rank = 0.0
    for rank, grade in enumerate(grades, start=1):
        if grade > 0:
            hits += 1
            precision_sum += hits / rank
            if hits == 1:
                reciprocal_rank = 1 / rank

    return {
        f"ndcg@{k}": _dcg(grades) / ideal_dcg if ideal_dcg else 0.0,
        f"map@{k}": precision_sum / ap_denominator if ap_denominator else 0.0,
        f"mrr@{k}": reciprocal_rank,
    }


def _paired_test(final, bm25, qids, metric, seed):
    differences = [final[qid][metric] - bm25[qid][metric] for qid in qids]
    observed_sum = math.fsum(differences)
    samples = 10_000
    rng = random.Random(seed)
    threshold = abs(observed_sum)
    extreme = 0
    for _ in range(samples):
        simulated_sum = math.fsum(
            difference if rng.getrandbits(1) else -difference
            for difference in differences
        )
        extreme += abs(simulated_sum) >= threshold
    return {
        "metric": metric,
        "delta": observed_sum / len(qids) if qids else 0.0,
        "p_value": (extreme + 1) / (samples + 1),
        "n_queries": len(qids),
        "samples": samples,
        "method": "two-sided paired Monte Carlo sign randomization",
    }


def evaluate(rankings, qrels, seed, k=10):
    """Evaluate every system on the same queries and compare final with BM25."""
    qids = sorted(qrels)
    metrics = (f"ndcg@{k}", f"map@{k}", f"mrr@{k}")
    ideal_dcg = {}
    ap_denominator = {}
    for qid in qids:
        grades = qrels[qid].values()
        ideal_dcg[qid] = _dcg(sorted(grades, reverse=True)[:k])
        ap_denominator[qid] = min(sum(grade > 0 for grade in grades), k)

    per_query = {}
    summary = {}
    for method, by_query in sorted(rankings.items()):
        scores = {
            qid: _query_metrics(
                by_query.get(qid, ()), qrels[qid], ideal_dcg[qid], ap_denominator[qid], k
            )
            for qid in qids
        }
        per_query[method] = scores
        summary[method] = {
            metric: math.fsum(score[metric] for score in scores.values()) / len(qids)
            if qids
            else 0.0
            for metric in metrics
        }

    paired = {}
    if "final" in per_query and "bm25" in per_query:
        paired = _paired_test(per_query["final"], per_query["bm25"], qids, metrics[0], seed)
    return {"summary": summary, "per_query": per_query, "paired": paired}


def write_pool(path, rankings, queries, documents, qrels, k=10):
    """Write the union of each system's top k, with one row per query and document."""
    columns = (
        "query_id",
        "query",
        "document_id",
        "title",
        "text",
        "url",
        "benchmark_grade",
        "grade",
        "systems",
    )
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for qid, query in sorted(queries.items()):
            systems_by_doc = {}
            for method, by_query in sorted(rankings.items()):
                for doc_id in by_query.get(qid, ())[:k]:
                    systems_by_doc.setdefault(doc_id, []).append(method)
            judgments = qrels.get(qid, {})
            for doc_id, methods in sorted(systems_by_doc.items()):
                doc = documents[doc_id]
                writer.writerow(
                    (
                        qid,
                        query,
                        doc_id,
                        doc["title"],
                        doc["text"],
                        doc["url"],
                        judgments.get(doc_id, ""),
                        "",
                        ";".join(methods),
                    )
                )
