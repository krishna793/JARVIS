"""Controlled local cross-encoder reranking benchmark for JARVIS.

Run from project root:
    .\\.venv\\Scripts\\python.exe tests\\benchmark_retrieval_cross_encoder.py

The script reuses the adversarial dataset from benchmark_retrieval_adversarial_v2.py,
creates a temporary SQLite database, and never changes production memory.
"""

from __future__ import annotations

import re
import sys
import tempfile
import time
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Reuse the exact 16-conversation / 50-query benchmark fixture.
from benchmark_retrieval_adversarial_v2 import (  # type: ignore
    DATASET,
    TEST_CASES as ORIGINAL_TEST_CASES,
    create_test_memory,
    seed_dataset,
)

from memory.semantic_conversation_retriever import SemanticConversationRetriever
from services.embedding_service import EmbeddingService
from services.conversation_indexer import ConversationIndexer

MODEL_DIR = PROJECT_ROOT / "models" / "cross-encoder-ms-marco-MiniLM-L-6-v2"
MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SEMANTIC_THRESHOLD = 0.35
CANDIDATE_LIMIT = 16
FINAL_LIMIT = 5
BATCH_SIZE = 16
MAX_LENGTH = 256


def corrected_test_cases(title_to_id):
    """Remove labels not represented in this benchmark's 16-item dataset.

    Application Security maps to Network Security for the API/network-security
    example. Study Planning is removed because no such conversation exists.
    """
    valid_titles = set(title_to_id)
    corrected = []
    for case in ORIGINAL_TEST_CASES:
        expected = []
        for title in case["expected"]:
            mapped = "Network Security" if title == "Application Security" else title
            if mapped in valid_titles and mapped not in expected:
                expected.append(mapped)
        corrected.append({**case, "expected": expected})
    return corrected


def load_cross_encoder():
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Install transformers and a compatible PyTorch build first."
        ) from exc

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Local model not found: {MODEL_DIR}\n"
            "Download it once while online using the command provided with this benchmark, "
            "then rerun offline."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True
    ).to(device)
    model.eval()
    return torch, tokenizer, model, device


def score_pairs(torch, tokenizer, model, device, pairs):
    scores = []
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[start : start + BATCH_SIZE]
            encoded = tokenizer(
                [p[0] for p in batch],
                [p[1] for p in batch],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            if logits.shape[-1] == 1:
                batch_scores = logits[:, 0]
            else:
                batch_scores = logits[:, -1]
            scores.extend(batch_scores.detach().float().cpu().tolist())
    return scores, time.perf_counter() - started


def metrics_for(ranked, expected_ids):
    ids = [item["conversation_id"] for item in ranked[:FINAL_LIMIT]]
    if not expected_ids:
        return {"tp": 0, "fp": len(ids), "fn": 0, "top1": 0, "r3": 0, "mrr": 0.0, "rejected": int(not ids)}
    returned = set(ids)
    ranks = [i for i, cid in enumerate(ids, 1) if cid in expected_ids]
    return {
        "tp": len(returned & expected_ids),
        "fp": len(returned - expected_ids),
        "fn": len(expected_ids - returned),
        "top1": int(bool(ids) and ids[0] in expected_ids),
        "r3": int(any(cid in expected_ids for cid in ids[:3])),
        "mrr": 1 / ranks[0] if ranks else 0.0,
        "rejected": 0,
    }


def summarize(records):
    tp = sum(r["metrics"]["tp"] for r in records)
    fp = sum(r["metrics"]["fp"] for r in records)
    fn = sum(r["metrics"]["fn"] for r in records)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    positives = [r for r in records if r["expected"]]
    negatives = [r for r in records if not r["expected"]]
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "top1": sum(r["metrics"]["top1"] for r in positives) / len(positives),
        "r3": sum(r["metrics"]["r3"] for r in positives) / len(positives),
        "mrr": sum(r["metrics"]["mrr"] for r in positives) / len(positives),
        "neg_reject": sum(r["metrics"]["rejected"] for r in negatives) / len(negatives),
        "counts": f"{tp}/{fp}/{fn}",
    }


def main():
    print("=" * 105)
    print("JARVIS LOCAL CROSS-ENCODER RERANKING BENCHMARK")
    print("=" * 105)
    print(f"Conversations: {len(DATASET)} | Queries: {len(ORIGINAL_TEST_CASES)}")
    print(f"Semantic threshold: {SEMANTIC_THRESHOLD:.3f} | Candidate pool: {CANDIDATE_LIMIT} | Final: {FINAL_LIMIT}")
    print("Temporary database only; production memory and retrieval settings are unchanged.\n")

    torch, tokenizer, model, device = load_cross_encoder()
    print(f"Cross-encoder: {MODEL_ID}")
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory(prefix="jarvis_cross_encoder_") as temp_dir:
        memory = create_test_memory(Path(temp_dir) / "benchmark.db")
        title_to_id = seed_dataset(memory)
        id_to_title = {cid: title for title, cid in title_to_id.items()}
        test_cases = corrected_test_cases(title_to_id)

        embedding_service = EmbeddingService()
        indexer = ConversationIndexer(memory, embedding_service)
        print("\nIndexing benchmark conversations...")
        print(indexer.index_pending_conversations())

        retriever = SemanticConversationRetriever(
            memory, embedding_service, similarity_threshold=SEMANTIC_THRESHOLD
        )

        records_by_method = {"SEMANTIC": [], "CROSS-ENCODER": []}
        total_cross_time = 0.0
        candidate_recall_hits = 0
        positive_query_count = 0
        diagnostics = []

        for case in test_cases:
            expected_ids = {title_to_id[t] for t in case["expected"]}
            candidates = retriever.retrieve(case["query"], limit=CANDIDATE_LIMIT)
            baseline = candidates[:FINAL_LIMIT]

            # A reranker cannot recover a relevant item missing from this pool.
            if expected_ids:
                positive_query_count += 1
                if any(c["conversation_id"] in expected_ids for c in candidates):
                    candidate_recall_hits += 1

            pairs = []
            for item in candidates:
                title = id_to_title.get(item["conversation_id"], "")
                passage = f"{title}. {item.get('user_content', '')} {item.get('assistant_content', '')}"
                pairs.append((case["query"], passage))

            scores, elapsed = score_pairs(torch, tokenizer, model, device, pairs)
            total_cross_time += elapsed
            reranked = [dict(item, cross_encoder_score=score) for item, score in zip(candidates, scores)]
            reranked.sort(key=lambda item: item["cross_encoder_score"], reverse=True)

            for method, results in (("SEMANTIC", baseline), ("CROSS-ENCODER", reranked[:FINAL_LIMIT])):
                records_by_method[method].append({
                    "category": case["category"],
                    "query": case["query"],
                    "expected": case["expected"],
                    "results": results,
                    "metrics": metrics_for(results, expected_ids),
                })

            diagnostics.append((case, baseline, reranked[:FINAL_LIMIT]))

        print("\n" + "=" * 105)
        print("OVERALL RESULTS")
        print("=" * 105)
        print(f"{'Method':<17}{'Precision':<11}{'Recall':<10}{'F1':<9}{'Top-1':<9}{'Recall@3':<11}{'MRR':<9}{'Neg Reject':<12}{'TP/FP/FN'}")
        for method, records in records_by_method.items():
            s = summarize(records)
            print(f"{method:<17}{s['precision']:<11.3f}{s['recall']:<10.3f}{s['f1']:<9.3f}{s['top1']:<9.3f}{s['r3']:<11.3f}{s['mrr']:<9.3f}{s['neg_reject']:<12.3f}{s['counts']}")

        print(f"\nCandidate-pool recall: {candidate_recall_hits}/{positive_query_count} positive queries")
        print(f"Cross-encoder scoring time: {total_cross_time:.3f}s total; {total_cross_time / len(test_cases):.4f}s/query average")
        if device == "cuda":
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"Peak allocated GPU memory: {peak_mb:.1f} MiB")

        print("\nCATEGORY-WISE RANKING")
        for category in ("Paraphrase", "Similar-topic", "Ambiguous", "Short"):
            print(f"\n{category}")
            for method, records in records_by_method.items():
                group = [r for r in records if r["category"] == category and r["expected"]]
                if group:
                    top1 = sum(r["metrics"]["top1"] for r in group) / len(group)
                    r3 = sum(r["metrics"]["r3"] for r in group) / len(group)
                    mrr = sum(r["metrics"]["mrr"] for r in group) / len(group)
                    print(f"  {method:<14} Top-1={top1:.3f} Recall@3={r3:.3f} MRR={mrr:.3f}")
            if category == "Short":
                continue
        unrelated = [r for r in records_by_method["CROSS-ENCODER"] if r["category"] == "Unrelated"]
        rejected = sum(r["metrics"]["rejected"] for r in unrelated)
        print(f"\nCross-encoder unrelated rejection: {rejected}/{len(unrelated)}")

        print("\nQUERY DIAGNOSTICS (semantic -> cross-encoder)")
        for case, baseline, reranked in diagnostics:
            if case["category"] in ("Unrelated", "Ambiguous") or any(
                item["conversation_id"] in {title_to_id[t] for t in case["expected"]}
                for item in baseline[:1]
            ):
                before = [id_to_title[x["conversation_id"]] for x in baseline[:3]]
                after = [id_to_title[x["conversation_id"]] for x in reranked[:3]]
                print(f"[{case['category']}] {case['query']}")
                print(f"  Semantic: {before}")
                print(f"  Cross:    {after}")

        print("\nBenchmark complete. Production database and retrieval code were not modified.")


if __name__ == "__main__":
    main()
