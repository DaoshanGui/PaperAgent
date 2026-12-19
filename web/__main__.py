"""Run with python -m web --model deepseek-flash."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="启动 PaperAgent 本地网页工作台")
    parser.add_argument("--strategy", choices=("tools", "legacy", "planned"), help="本地论文取证策略")
    parser.add_argument("--ranking", choices=("hybrid_rerank", "evidence_rerank"), help="本地论文重排策略")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", type=Path, default=Path(".paperagent"))
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    import uvicorn

    from config import load_config
    from web.app import create_app

    config = load_config()
    config["model"] = args.model
    if args.strategy:
        config["evidence_strategy"] = args.strategy
    if args.ranking:
        config["ranking"] = args.ranking
    if config.get("ranking") == "evidence_rerank" and config.get("evidence_strategy") == "legacy":
        parser.error("evidence_rerank 需要 tools 或 planned 策略")
    app = create_app(config, args.data_dir)
    print(f"PaperAgent：http://127.0.0.1:{args.port}  数据目录：{args.data_dir.resolve()}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
