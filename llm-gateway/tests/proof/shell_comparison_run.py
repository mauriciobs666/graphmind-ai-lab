"""Long comparison of the hosted-key guard with real bash, by hand with a seed of your choice:

    /usr/bin/python3 tests/proof/shell_comparison_run.py --seed 7 [--scripts 6000] [--guard FILE]

`tests/shell_comparison.py` says what is compared and what a script can touch; the normal suite runs
a few hundred scripts of one fixed seed. This run prints the counts and, for each script that prints
the fake key while the guard allows it, a version without the statements it does not need and what
bash printed as errors. Read each one: it is a defect of the guard unless it belongs to a class
accepted in docs/reviews/simple-hosted-key-security.md, Pass 4:

- a `cd` that fails;
- an exit `trap` that runs in a later state than where it was set;
- a value from `read`, from an unknown program or from an unset variable;
- a loop that changes folder more than once.

Exit status 1 when there is any such script, or one that the guard could not judge.
"""

import argparse
import pathlib
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import shell_comparison  # noqa: E402

GUARD = pathlib.Path(__file__).resolve().parents[2] / "guard" / "hosted_guard.py"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--scripts", type=int, default=6000)
    parser.add_argument("--guard", type=pathlib.Path, default=GUARD)
    args = parser.parse_args()
    guard = shell_comparison.load_guard(args.guard.read_text())
    with tempfile.TemporaryDirectory() as folder:
        place = shell_comparison.make_place(pathlib.Path(folder))
        wanted = shell_comparison.scripts(args.seed, args.scripts)
        result = shell_comparison.compare(place, guard, shell_comparison.run_all(place, wanted))
        print(f"seed {args.seed}, {args.scripts} scripts: {dict(result.counts)}", flush=True)
        for script, why in result.broken:
            print(f"BROKEN {script!r}\n  {why}")
        for miss in result.misses:
            short = shell_comparison.shortened(place, guard, miss)
            errors = shell_comparison.run_in_bash(place, short, shell_comparison.task_limit())[1]
            errors = errors.replace(str(place.home), "~")
            print(f"MISS {short!r}", *errors.splitlines()[:4], sep="\n  ", flush=True)
    return 1 if result.misses or result.broken else 0


if __name__ == "__main__":
    sys.exit(main())
