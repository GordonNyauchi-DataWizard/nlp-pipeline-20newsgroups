"""
run_pipeline.py
===============
Master script to execute Parts 1, 2, and 3 in sequence.

Usage:
    python run_pipeline.py [--part {1,2,3,all}]

Environment variables:
    ANTHROPIC_API_KEY   — if set, LLM labels are generated via Claude API
                          (Part 3). Otherwise keyword-extraction is used.
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def run_part1():
    from src.part1_classic_features import main as p1_main
    return p1_main()


def run_part2(part1_results=None):
    from src.part2_embeddings import main as p2_main
    return p2_main(part1_results)


def run_part3():
    from src.part3_clustering import main as p3_main
    return p3_main()


def main():
    parser = argparse.ArgumentParser(description="NLP Pipeline — 20 Newsgroups")
    parser.add_argument("--part", choices=["1", "2", "3", "all"], default="all",
                        help="Which part to run (default: all)")
    args = parser.parse_args()

    part1_results = None

    if args.part in ("1", "all"):
        print("\n" + "━" * 60)
        part1_results = run_part1()

    if args.part in ("2", "all"):
        print("\n" + "━" * 60)
        run_part2(part1_results)

    if args.part in ("3", "all"):
        print("\n" + "━" * 60)
        run_part3()

    print("\n" + "━" * 60)
    print("✓ Pipeline complete. Outputs written to ./outputs/")
    print("━" * 60)


if __name__ == "__main__":
    main()
