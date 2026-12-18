import argparse
import json
from pathlib import Path

from .pipeline import run_factory
from .runner import AgentRunner


def main():
    parser = argparse.ArgumentParser(description="ForgeAI agent factory")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build and evaluate an agent")
    build.add_argument("brief")
    build.add_argument("documents")
    build.add_argument("--output", required=True)
    build.add_argument("--audience")
    build.add_argument("--tone")
    build.add_argument("--scope")
    build.add_argument("--max-iterations", type=int, default=3)

    chat = sub.add_parser("chat", help="Chat with a generated agent")
    chat.add_argument("agent")
    chat.add_argument("documents")
    chat.add_argument("--question")

    args = parser.parse_args()
    if args.command == "build":
        answers = {}
        if args.audience:
            answers["audience"] = args.audience
        if args.tone:
            answers["tone"] = args.tone
        if args.scope:
            answers["scope"] = args.scope
        report = run_factory(
            args.brief,
            Path(args.documents),
            Path(args.output),
            answers,
            args.max_iterations,
        )
        print(json.dumps(report, indent=2))
    else:
        runner = AgentRunner(Path(args.agent), Path(args.documents))
        if args.question:
            print(runner.chat(args.question))
        else:
            print("ForgeAI chat runner. Type 'exit' to quit.")
            while True:
                question = input("> ").strip()
                if question.lower() in {"exit", "quit"}:
                    break
                print(runner.chat(question))


if __name__ == "__main__":
    main()
