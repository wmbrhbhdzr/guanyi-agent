import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guanyi.ai.llamacpp import LOCAL_MODEL, LlamaCppTextClient
from guanyi.app.analysis_service import AnalysisService
from guanyi.app.observation_service import ObservationService
from guanyi.core.errors import GuanyiError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("observation_id")
    parser.add_argument("--model", default=LOCAL_MODEL)
    parser.add_argument("--inspect", action="store_true", help="只核对确认版的规则、资料和缺口，不请求模型或写分析记录")
    args = parser.parse_args()
    observations = ObservationService()
    service = AnalysisService(
        observations, client=object(), local_client=LlamaCppTextClient(args.model),
        out_dir="data/local-lab/analysis", timeout_s=60,
    )
    try:
        observations.load(args.observation_id)
        if args.inspect:
            print(json.dumps(service.inspect_knowledge(args.observation_id), ensure_ascii=False, indent=2))
            return
        job = service.run(service.start(args.observation_id, backend="local")["analysis_id"])
    except GuanyiError as exc:
        parser.error(str(exc))
    print(json.dumps({
        key: job.get(key) for key in ("analysis_id", "observation_id", "observation_revision",
            "state", "model", "proposal", "check", "source_gaps", "error", "summary", "elapsed_ms")
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
