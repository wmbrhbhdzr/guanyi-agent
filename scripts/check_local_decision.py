import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guanyi.ai.llamacpp import LOCAL_MODEL, LlamaCppTextClient
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observation_id")
    parser.add_argument("--model", default=LOCAL_MODEL)
    args = parser.parse_args()
    observations = ObservationService()
    observations.load(args.observation_id)
    service = AnalysisService(
        observations, local_client=LlamaCppTextClient(args.model),
        out_dir="data/local-lab/analysis", timeout_s=60,
    )
    job = service.run(service.start(args.observation_id, backend="local")["analysis_id"])
    print(json.dumps({
        key: job.get(key) for key in ("analysis_id", "observation_id", "observation_revision",
            "state", "model", "proposal", "check", "error", "summary", "elapsed_ms")
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
