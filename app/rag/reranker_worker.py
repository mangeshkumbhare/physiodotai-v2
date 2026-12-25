"""Isolated process for BGE cross-encoder inference."""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from contextlib import redirect_stdout

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from config.settings import settings


def main() -> int:
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
    logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
    warnings.filterwarnings("ignore", message=".*UNEXPECTED.*")

    try:
        with redirect_stdout(sys.stderr), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(settings.reranker_model)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        return 1

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("shutdown") is True:
                break
            query = request["query"]
            passages = request["passages"]
            with redirect_stdout(sys.stderr):
                scores = model.predict([(query, passage) for passage in passages])
            print(json.dumps({"scores": [float(score) for score in scores]}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
