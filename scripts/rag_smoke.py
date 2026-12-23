#!/usr/bin/env python3
"""DevResearchAgent two-node RAG smoke test (synthetic corpus v1).

Run each stage in a separate process. No production collection is deleted.
Default Qdrant URL assumes a Windows-to-Linux SSH tunnel on port 16333.
"""
import argparse
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from urllib.request import Request, urlopen

# Fictional project data. No proprietary information is used.
CORPUS = [
    ("D01", "gateway-timeout.md", "网关错误码 GW-504-A 表示上游请求超时。项目 Atlas 的网关读取超时为 17 秒；幂等请求最多重试 2 次。"),
    ("D02", "gateway-auth.md", "网关错误码 GW-401-B 表示访问令牌失效。应刷新令牌后重新发送请求，禁止直接无限重试。"),
    ("D03", "index-policy.md", "Atlas 知识库的文档索引版本号为 IDX-42。分块窗口设为 384 tokens，分块重叠为 64 tokens。"),
    ("D04", "backup.md", "Atlas 数据库每天凌晨 02:30 执行快照备份，备份保存 11 天。恢复测试必须使用隔离环境。"),
    ("D05", "deploy.md", "Atlas 发布失败时，值班研发人员执行版本回滚至最近一次验证通过的制品，并检查服务健康状态。"),
    ("D06", "logging.md", "Atlas 日志采集组件不记录用户访问令牌和 API Key。诊断时使用 request_id 关联调用链。"),
    ("D07", "gateway-recovery.md", "Atlas 网关超时达到重试上限后，需打开告警并记录 request_id，以便后续排查。"),
    ("D08", "cache.md", "Atlas 的配置缓存过期时间为 43 秒。更新配置成功后，应主动失效旧缓存。"),
]
QUESTIONS = [
    {"id": "Q1", "question": "GW-504-A 是什么错误？网关读超时是几秒？", "relevant": ["D01"], "expected": "上游请求超时，17 秒。"},
    {"id": "Q2", "question": "系统什么时候备份？历史备份保留多久？", "relevant": ["D04"], "expected": "每天 02:30，11 天。"},
    {"id": "Q3", "question": "发布出了问题，如何恢复到之前稳定的版本？", "relevant": ["D05"], "expected": "回滚最近一次验证通过的制品并检查健康状态。"},
    {"id": "Q4", "question": "Atlas 网关超时如何重试，超过上限如何处理？", "relevant": ["D01", "D07"], "expected": "幂等请求最多重试 2 次，超过上限告警并记录 request_id。"},
    {"id": "Q5", "question": "Atlas 的企业年度研发预算是多少人民币？", "relevant": [], "expected": "资料不足，不能确定。"},
]


def package_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(hits, relevant, k=3):
    if not relevant:
        return None  # no-answer cases assess generation, not recall
    relevant = set(relevant)
    flags = [int(h["doc_id"] in relevant) for h in hits[:k]]
    dcg = sum(v / math.log2(i + 2) for i, v in enumerate(flags))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {"recall": len({h["doc_id"] for h in hits[:k]} & relevant) / len(relevant),
            "mrr": next((1 / (i + 1) for i, v in enumerate(flags) if v), 0.0),
            "ndcg": dcg / ideal}


def summarize(report):
    strategies = {}
    for name in ("S1", "S2", "S3", "S4"):
        rows = [metrics(r["results"][name], r["relevant"])
                for r in report["questions"]
                if name in r["results"] and r["relevant"]]
        if rows:
            strategies[name] = {k + "@3": sum(r[k] for r in rows) / len(rows)
                                for k in ("recall", "mrr", "ndcg")}
    report["metrics"] = strategies
    print(json.dumps(strategies, indent=2))


def retrieve(args):
    import torch
    from FlagEmbedding import BGEM3FlagModel
    from qdrant_client import QdrantClient, models

    use_gpu = args.device.startswith("cuda")
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use your verified .venv-models.")
    client = QdrantClient(url=args.qdrant_url, api_key=os.getenv("QDRANT_API_KEY") or None,
                          timeout=30, prefer_grpc=False)
    print("Qdrant connection OK:", client.get_collections())
    collection = "devresearch_smoke_" + uuid.uuid4().hex[:12]
    print("Experiment collection:", collection)
    t = time.perf_counter()
    model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=use_gpu, devices=[args.device])
    model_load_s = time.perf_counter() - t

    def encode(texts):
        t0 = time.perf_counter()
        encoded = model.encode(texts, batch_size=1, max_length=256, return_dense=True,
                               return_sparse=True, return_colbert_vecs=False)
        if use_gpu:
            torch.cuda.synchronize()
        vectors = []
        for dense, weights in zip(encoded["dense_vecs"], encoded["lexical_weights"]):
            dv = [float(v) for v in dense]
            if len(dv) != 1024:
                raise RuntimeError(f"Unexpected BGE-M3 dimension: {len(dv)}")
            items = sorted((int(k), float(v)) for k, v in weights.items())
            sv = models.SparseVector(indices=[i for i, _ in items], values=[v for _, v in items])
            vectors.append((dv, sv))
        return vectors, (time.perf_counter() - t0) * 1000

    vectors, index_encoding_ms = encode([row[2] for row in CORPUS])
    client.create_collection(
        collection_name=collection,
        vectors_config={"dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams()},
    )
    points = [
        models.PointStruct(id=i, vector={"dense": dv, "sparse": sv},
                           payload={"doc_id": doc, "source": source, "text": content})
        for i, ((doc, source, content), (dv, sv)) in enumerate(zip(CORPUS, vectors), 1)
    ]
    t = time.perf_counter()
    client.upsert(collection_name=collection, points=points, wait=True)
    upsert_ms = (time.perf_counter() - t) * 1000
    count_1 = client.count(collection_name=collection, exact=True).count
    client.upsert(collection_name=collection, points=points, wait=True)
    count_2 = client.count(collection_name=collection, exact=True).count
    if count_1 != len(CORPUS) or count_2 != count_1:
        raise RuntimeError(f"Idempotency failed: {count_1=} {count_2=}")
    print(f"Idempotency OK: {count_1} -> {count_2} points.")

    def query(**kwargs):
        t0 = time.perf_counter()
        result = client.query_points(collection_name=collection, with_payload=True, **kwargs)
        rows = [{**p.payload, "score": float(p.score)} for p in result.points]
        return rows, (time.perf_counter() - t0) * 1000

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": "synthetic-v1",
        "collection": collection,
        "qdrant_url": args.qdrant_url,
        "environment": {"python": sys.version.split()[0],
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "flagembedding": package_version("FlagEmbedding"),
                        "qdrant_client": package_version("qdrant-client"),
                        "device": args.device},
        "embedding_model": "BAAI/bge-m3",
        "idempotency_counts": [count_1, count_2],
        "embedding_load_s": model_load_s,
        "index_encoding_ms": index_encoding_ms,
        "upsert_ms": upsert_ms,
        "questions": [],
    }
    for q in QUESTIONS:
        [(dv, sv)], encode_ms = encode([q["question"]])
        s1, ms1 = query(query=dv, using="dense", limit=3)
        s2, ms2 = query(query=sv, using="sparse", limit=3)
        s3, ms3 = query(
            prefetch=[models.Prefetch(query=dv, using="dense", limit=5),
                      models.Prefetch(query=sv, using="sparse", limit=5)],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=5,
        )
        report["questions"].append({**q, "encode_ms": encode_ms,
                                    "results": {"S1": s1, "S2": s2, "S3": s3},
                                    "latency_ms": {"S1": ms1, "S2": ms2, "S3": ms3}})
        print(q["id"], {k: [r["doc_id"] for r in v[:3]]
                         for k, v in report["questions"][-1]["results"].items()})
    if use_gpu:
        report["embedding_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        report["embedding_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
    summarize(report)
    save(args.out, report)
    print("Saved:", args.out, "(the process will now release model memory)")


def rerank(args):
    import torch
    from FlagEmbedding import FlagReranker
    report = read(args.out)
    use_gpu = args.device.startswith("cuda")
    if use_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    t = time.perf_counter()
    model = FlagReranker("BAAI/bge-reranker-v2-m3", use_fp16=use_gpu, devices=[args.device])
    report["reranker_load_s"] = time.perf_counter() - t
    report["reranker_model"] = "BAAI/bge-reranker-v2-m3"
    report["reranker_device"] = args.device
    for q in report["questions"]:
        candidates = q["results"]["S3"]
        if candidates:
            t0 = time.perf_counter()
            scores = model.compute_score([[q["question"], d["text"]] for d in candidates],
                                         batch_size=1, normalize=True)
            if use_gpu:
                torch.cuda.synchronize()
            if len(candidates) == 1:
                try:
                    scores = list(scores)
                except TypeError:
                    scores = [scores]
            q["results"]["S4"] = sorted(
                [{**d, "rrf_score": d["score"], "score": float(s)}
                 for d, s in zip(candidates, scores, strict=True)],
                key=lambda x: x["score"], reverse=True)[:3]
            q["rerank_ms"] = (time.perf_counter() - t0) * 1000
        else:
            q["results"]["S4"], q["rerank_ms"] = [], 0.0
        print(q["id"], "S4", [d["doc_id"] for d in q["results"]["S4"]])
    if use_gpu:
        report["reranker_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
        report["reranker_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
    summarize(report)
    save(args.out, report)


def answer(args):
    report = read(args.out)
    model = args.model or ("qwen2.5:3b" if args.provider == "ollama" else "deepseek-flash")
    if args.provider == "deepseek":
        # Cloud requests are explicit and use only this script's synthetic corpus.
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(Path.cwd() / ".env")
        client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com",
                        timeout=120, max_retries=0)
    for q in report["questions"]:
        if args.question and q["id"] != args.question:
            continue
        candidates = q["results"][args.strategy][:3]
        context = "\n".join(f'[{d["doc_id"]}] ({d["source"]}) {d["text"]}' for d in candidates)
        messages = [
            {"role": "system", "content": "你是研发知识库助手。只能依据用户提供的资料回答。"
             "每项事实附上对应资料编号如 [D01]。如果缺少直接依据，明确说资料不足。"
             "不得编造数字、来源或答案。"},
            {"role": "user", "content": f"资料：\n{context}\n\n问题：{q['question']}"},
        ]
        t = time.perf_counter()
        if args.provider == "ollama":
            payload = {"model": model, "messages": messages, "stream": False,
                       "keep_alive": 0, "options": {"num_ctx": 2048, "num_predict": 256, "temperature": 0}}
            req = Request(args.ollama_url.rstrip("/") + "/api/chat",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=180) as response:
                raw = json.load(response)
            content = raw["message"]["content"]
            runtime = {k: raw[k] for k in ("load_duration", "prompt_eval_count",
                                           "prompt_eval_duration", "eval_count", "eval_duration") if k in raw}
        else:
            result = client.chat.completions.create(model=model, messages=messages,
                    max_tokens=256, temperature=0, extra_body={"thinking": {"type": "disabled"}})
            content = result.choices[0].message.content
            runtime = result.usage.model_dump() if result.usage else {}
        record = {"provider": args.provider, "model": model, "strategy": args.strategy,
                  "context_ids": [d["doc_id"] for d in candidates], "answer": content,
                  "expected": q["expected"], "elapsed_ms": (time.perf_counter() - t) * 1000,
                  "runtime": runtime, "answer_correct_manual": None, "citations_correct_manual": None}
        q.setdefault("answers", {})[f"{args.provider}:{model}:{args.strategy}"] = record
        print(f"\n{q['id']} {q['question']}\n{content}\nExpected: {q['expected']}")
        save(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["retrieve", "rerank", "answer", "self-test"])
    parser.add_argument("--out", type=Path, default=Path("artifacts/rag_smoke.json"))
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:16333"))
    parser.add_argument("--ollama-url", default=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--provider", choices=["ollama", "deepseek"], default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--strategy", choices=["S1", "S2", "S3", "S4"], default="S4")
    parser.add_argument("--question", choices=[q["id"] for q in QUESTIONS])
    args = parser.parse_args()
    if args.stage == "self-test":
        hits = [{"doc_id": "A"}, {"doc_id": "X"}, {"doc_id": "B"}]
        result = metrics(hits, ["A", "B"])
        assert result["recall"] == result["mrr"] == 1
        assert math.isclose(result["ndcg"], 1.5 / (1 + 1 / math.log2(3)))
        assert metrics(hits, []) is None
        print("Metric self-test passed.")
    else:
        {"retrieve": retrieve, "rerank": rerank, "answer": answer}[args.stage](args)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    main()
