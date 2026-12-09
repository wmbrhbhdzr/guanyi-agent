"""Replay the three experiment 9 retrieval variants from the frozen experiment 8 tree."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "evaluation" / "exp9"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_case(case, version, attempt, kb):
    from guanyi.app.analysis_service import AnalysisService
    from guanyi.knowledge import Retriever

    searches = []

    class TracedRetriever(Retriever):
        def search(self, query, top_k=3, **kwargs):
            result = super().search(query, top_k=top_k, **kwargs)
            searches.append({"query": query, "top_k": top_k, "ok": result["ok"],
                             "ranked": [[h["chunk_id"], h["title"], h["score"]]
                                        for h in result["hits"]]})
            return result

    # The analysis service normally reuses its index. Build a fresh identical index
    # before timing each call to isolate retrieval from disk and startup latency.
    retriever = TracedRetriever(kb_dir=kb)
    service = AnalysisService(None, client=object(), retriever=retriever)
    row = {"id": case["id"], "task_id": f"{version}-{case['id']}-{attempt}",
           "input": case["input"], "expected": case["expected"], "trace": searches,
           "output": [], "error": None, "manual_review": None}
    started = time.perf_counter()
    try:
        sources = service._sources(case["input"])
        row["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        row["output"] = sources
        actual = []
        for source in sources:
            chunks = [c for c in retriever.chunks if c.title == source["title"]
                      and c.source == source["source"] and c.text[:1400] == source["text"]]
            if len(chunks) != 1:
                raise ValueError("引文与冻结资料无法唯一对应")
            chunk = chunks[0]
            kind = {"铁甲战士 · 卡牌": "卡牌", "机制 · 关键词与状态": "状态"}.get(chunk.section, chunk.section)
            actual.append(kind + "/" + chunk.title.partition("【")[2].partition("】")[0])
        row["actual"] = actual
        row["passed"] = (actual == case["expected"] and
                         [s["id"] for s in sources] == [f"K{i+1}" for i in range(len(actual))])
        if not row["passed"]:
            row["error"] = "引用类别、名称、顺序或编号与期望不符"
    except Exception as exc:
        row.setdefault("elapsed_ms", round((time.perf_counter() - started) * 1000, 3))
        row.update(passed=False, error=f"{type(exc).__name__}: {exc}")
    return row


def worker(tree, version, destination):
    sys.path.insert(0, str(tree))
    config = read(LAB / "config.json")
    cases = read(LAB / "cases.json")
    output = {"version": version, "base": config["base"], "model_calls": 0,
              "case_file_sha256": hashlib.sha256((LAB / "cases.json").read_bytes()).hexdigest(),
              "service_sha256": hashlib.sha256((tree / "guanyi/app/analysis_service.py").read_bytes()).hexdigest(),
              "cases": [], "repeat_runs": []}

    def checkpoint():
        rows = output["cases"]
        passed = sum(r["passed"] for r in rows)
        output["summary"] = {"passed": passed, "failed": len(rows)-passed,
                             "unexecuted": [c["id"] for c in cases[len(rows):]],
                             "pass_pct": round(100 * passed / len(cases), 2),
                             "mean_ms": round(sum(r["elapsed_ms"] for r in rows)/len(rows), 3) if rows else None}
        save(destination, output)

    checkpoint()
    for case in cases:
        output["cases"].append(run_case(case, version, 1, tree / "knowledge"))
        checkpoint()
    if version in ("baseline", "round2"):
        for case in cases:
            if case["id"] in config["repeat_cases"]:
                for attempt in range(2, config["repetitions"] + 1):
                    output["repeat_runs"].append(run_case(case, version, attempt, tree / "knowledge"))
                    checkpoint()
    print(version, output["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/exp9-replay")
    parser.add_argument("--worker", nargs=2, metavar=("TREE", "VERSION"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        tree, version = args.worker
        worker(Path(tree), version, args.out)
        return
    config = read(LAB / "config.json")
    args.out.mkdir(parents=True, exist_ok=True)
    git = ["git", "-c", "safe.directory=" + ROOT.as_posix(), "-C", str(ROOT)]
    archive = subprocess.check_output(git + ["archive", "--format=zip", config["base"], "guanyi", "knowledge"])
    for version, patches in config["versions"].items():
        with tempfile.TemporaryDirectory() as folder:
            tree = Path(folder)
            with ZipFile(io.BytesIO(archive)) as files:
                files.extractall(tree)
            for patch in patches:
                subprocess.run(["git", "apply", str(LAB / patch)], cwd=tree, check=True)
            subprocess.run([sys.executable, "-X", "utf8", __file__, "--worker", folder, version,
                            "--out", str(args.out.resolve() / (version + ".json"))],
                           cwd=tree, env={**os.environ, "PYTHONHASHSEED": "0"}, check=True)


if __name__ == "__main__":
    main()
