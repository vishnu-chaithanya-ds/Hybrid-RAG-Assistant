"""Command line: python main.py ingest | python main.py ask "question" """
import argparse

from rag.config import setup_logging
from rag.exceptions import RagError
from rag.ingestion import build_index
from rag.rag_chain import RagAssistant


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Hybrid RAG assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="build the index from the PDF")
    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    args = parser.parse_args()

    try:
        if args.cmd == "ingest":
            print(f"Indexed {build_index()} chunks.")
        else:
            result = RagAssistant().ask(args.question)
            print(result.text)
            print("\nSources (pages):", sorted({d.metadata.get("page") for d in result.sources}))
    except RagError as err:
        raise SystemExit(f"Error: {err}")


if __name__ == "__main__":
    main()
