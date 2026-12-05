"""Copy the runs listed in manifest.txt (logs, config, checkpoints, curves) and the evaluation CSVs from runs/ into docs/logs.

python docs/logs/publish.py [--runs-dir runs]

View anywhere after cloning: tensorboard --logdir docs/logs
"""
import argparse
import glob
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ("config.json", "progress.csv", "events.out.tfevents.*", "model.pt", "model_best.pt", "curve.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    args = p.parse_args()

    manifest = open(os.path.join(HERE, "manifest.txt")).read().splitlines()
    runs = [line.split("#")[0].strip() for line in manifest]
    for run in filter(None, runs):
        src, dst = os.path.join(args.runs_dir, run), os.path.join(HERE, run)
        if not os.path.isdir(src):
            print("missing", src)
            continue
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst)
        for pattern in FILES:
            for f in glob.glob(os.path.join(src, pattern)):
                shutil.copy2(f, dst)
    os.makedirs(os.path.join(HERE, "evals"), exist_ok=True)
    for f in glob.glob(os.path.join(args.runs_dir, "*eval*.csv")):
        shutil.copy2(f, os.path.join(HERE, "evals"))
    for f in glob.glob(os.path.join(args.runs_dir, "marl", "*.csv")) + glob.glob(os.path.join(args.runs_dir, "marl", "*.txt")):
        os.makedirs(os.path.join(HERE, "marl"), exist_ok=True)
        shutil.copy2(f, os.path.join(HERE, "marl"))
    print(f"published {len(list(filter(None, runs)))} runs to {HERE}")


if __name__ == "__main__":
    main()
