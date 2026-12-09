"""Replay four frozen confirmed observations against the running local text model."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guanyi.app.analysis_service import AnalysisService
from guanyi.knowledge import Retriever


class FrozenObservation:
    def __init__(self, case):
        self.case = case

    def confirmed_input(self, observation_id):
        if observation_id != self.case["id"]:
            raise ValueError(observation_id)
        return {**self.case, "task_id": observation_id, "game": "sts2",
                "run_id": "run-exp9", "source": {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/exp9-replay/local.json")
    out = parser.parse_args().out
    out.parent.mkdir(parents=True, exist_ok=True)
    cases = json.loads((ROOT / "evaluation/exp9/local-inputs.json").read_text(encoding="utf-8"))
    results = []
    with tempfile.TemporaryDirectory() as folder:
        for case in cases:
            service = AnalysisService(FrozenObservation(case), client=object(),
                                      retriever=Retriever(kb_dir=ROOT / "knowledge"), out_dir=folder)
            job = service.run(service.start(case["id"], backend="local")["analysis_id"])
            fields = ("analysis_id", "observation_revision", "backend", "model", "settings",
                      "prompt_version", "sources", "input_hash", "image_status", "attempts",
                      "state", "proposal", "candidate", "check", "error", "elapsed_ms", "usage")
            results.append({"id": case["id"], **{f: job.get(f) for f in fields}, "player_rating": None})
            out.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            print(case["id"], job["state"], flush=True)


if __name__ == "__main__":
    main()
