import argparse

from react_agent.service import ask_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="ReAct research assistant")
    parser.add_argument("question", nargs="+", help="Question to ask the agent")
    args = parser.parse_args()
    print(ask_agent(" ".join(args.question)))


if __name__ == "__main__":
    main()
