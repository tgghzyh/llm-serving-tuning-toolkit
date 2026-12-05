import argparse
import json
import time
from pathlib import Path
from urllib.request import urlopen

from .runner import pairs, read_suite, run_suite, save


def main():
    parser = argparse.ArgumentParser(description="Benchmark LLM services and select configurations by SLO.")
    commands = parser.add_subparsers(dest="action", required=True)
    env = commands.add_parser("probe")
    env.add_argument("--model-path", type=Path)
    env.add_argument("--out", type=Path, default=Path("environment.json"))
    for cmd in ("plan", "run"):
        p = commands.add_parser(cmd)
        p.add_argument("config", type=Path)
        p.add_argument("--profile")
        p.add_argument("--case")
        if cmd == "run":
            p.add_argument("--model-path", type=Path)
            p.add_argument("--revision")
            p.add_argument("--gpus", help="comma-separated allocated GPU indices")
            p.add_argument("--rounds", type=int)
            p.add_argument("--screen", action="store_true", help="one small screening round")
            p.add_argument("--report", type=Path, help="also export comparisons, choices and a chart")
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--all", action="store_true")
    for cmd in ("command", "serve"):
        deploy = commands.add_parser(cmd)
        deploy.add_argument("catalog", type=Path)
        deploy.add_argument("--profile", required=True)
        deploy.add_argument("--model-path", type=Path)
        deploy.add_argument("--revision")
        if cmd == "serve":
            deploy.add_argument("--gpus", required=True)
            deploy.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("result_dir", type=Path)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--objective", choices=["output_tok_s", "goodput_rps"], default="goodput_rps")
    report.add_argument("--slo", type=Path, help="override experiment SLOs with a YAML mapping")
    args = parser.parse_args()
    if args.action in ("command", "serve"):
        from .deployment import command, managed_server, profiles
        profile = profiles(args.catalog)[args.profile]
        if args.model_path:
            profile["model_path"] = str(args.model_path.resolve())
        if args.revision:
            profile["model_revision"] = args.revision
        if args.action == "command":
            print(json.dumps(command(profile), ensure_ascii=False, indent=2))
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            try:
                with managed_server(profile, args.out, args.gpus) as url:
                    print(url, flush=True)
                    while True:
                        time.sleep(5)
                        with urlopen(url + "/health", timeout=30) as response:
                            if response.status != 200:
                                raise RuntimeError("vLLM health check failed")
            except KeyboardInterrupt:
                return
    elif args.action == "probe":
        from .envprobe import probe
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save(args.out, probe(str(args.model_path) if args.model_path else None))
    elif args.action == "plan":
        cfg = read_suite(args.config)
        jobs = pairs(cfg, args.profile, args.case)
        print(json.dumps(dict(engine=cfg["engine"], pairs=len(jobs), jobs=jobs), indent=2))
    elif args.action == "run":
        out = run_suite(args)
        print(out)
        if args.report:
            from .report import generate
            generate(out, args.report)
        if json.loads((out/"manifest.json").read_text(encoding="utf-8"))["status"] != "COMPLETE":
            raise SystemExit(2)
    else:
        from .report import generate
        generate(args.result_dir, args.out, args.objective, args.slo)


if __name__ == "__main__":
    main()
