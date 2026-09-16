import argparse
import json
from .config import load_config
from .experiment import run
from .controlled import run as run_controlled
from .qwen import QwenClient


def main():
    parser = argparse.ArgumentParser(description="RUMI phase-one experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("synthetic", "online"):
        p = sub.add_parser(name)
        p.add_argument("--config", default=f"configs/{'synthetic' if name == 'synthetic' else 'online'}.yaml")
        p.add_argument("--output", required=True, help="New run directory; never overwrites")
        p.add_argument("--model-config", default="configs/model.yaml")
    p = sub.add_parser("controlled")
    p.add_argument("--config", default="configs/controlled-phase2.yaml")
    p.add_argument("--output", required=True, help="New run directory; never overwrites")
    p.add_argument("--model-config", default="configs/model.yaml")
    p = sub.add_parser("qwen-check")
    p.add_argument("--config", default="configs/model.yaml")
    p.add_argument("--prompt", default="Reply with OK.")
    args = parser.parse_args()
    if args.command == "qwen-check":
        client = QwenClient(load_config(args.config))
        client.health()
        print(json.dumps(client.chat([{"role": "user", "content": args.prompt}]), ensure_ascii=False, indent=2))
    elif args.command == "controlled":
        summary = run_controlled(load_config(args.config), args.output,
                                 load_config(args.model_config))
        print(json.dumps(summary["paired_comparisons"], indent=2))
    else:
        summary = run(load_config(args.config), args.output,
                      "static" if args.command == "synthetic" else "online", load_config(args.model_config))
        print(json.dumps(summary["paired_comparisons"], indent=2))


if __name__ == "__main__":
    main()
