import argparse
import sys

from config import validate_config
from agent import Agent


def main() -> None:
    validate_config()

    parser = argparse.ArgumentParser(description="CLI AI Agent")
    parser.add_argument(
        "--system",
        type=str,
        default="You are a helpful CLI agent with access to web_search and crawl_url.",
    )
    parser.add_argument(
        "--once", action="store_true", help="Run a single prompt from stdin and exit"
    )
    args = parser.parse_args()

    agent = Agent(system_prompt=args.system)

    if args.once:
        prompt = sys.stdin.read().strip()
        if not prompt:
            print("No stdin provided.")
            return
        print(agent.ask(prompt))
        return

    print("CLI Agent. Type :q to quit.")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user in {":q", ":quit", ":exit"}:
            break
        if not user:
            continue
        answer = agent.ask(user)
        print(answer)


if __name__ == "__main__":
    main()
