"""Run the pipeline in order: EDA -> preprocessing -> training -> evaluation.

The study is six models on all 36 columns, the same models at enrollment,
after semester 1 and after semester 2, then each column removed on its own.
There is no dummy model. The time-slice tables add precision and recall.

Usage:
    python run_all.py            # full run
    python run_all.py --quick    # smoke test: 3-fold CV, 1 repeat, no tuning
    python run_all.py --skip-eda # keep the existing eda/ folder
"""

import argparse
import time

from src import eda, evaluate, preprocess, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="fast smoke test")
    parser.add_argument("--skip-eda", action="store_true", help="do not regenerate eda/")
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel workers for training")
    args = parser.parse_args()

    steps = []
    if not args.skip_eda:
        steps.append(("EDA", lambda: eda.main([])))
    steps += [
        ("Preprocessing", lambda: preprocess.main([])),
        ("Training", lambda: train.main((["--quick"] if args.quick else []) + ["--n-jobs", str(args.n_jobs)])),
        ("Evaluation", lambda: evaluate.main([])),
    ]
    for name, step in steps:
        start = time.time()
        print(f"\n=== {name} ===")
        step()
        print(f"=== {name} done in {time.time() - start:.0f}s ===")


if __name__ == "__main__":
    main()
