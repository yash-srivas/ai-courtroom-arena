import os
import shutil
import subprocess
import sys


def check_kaggle_auth():
    """Verify Kaggle API credentials exist before running CLI commands."""
    cred = os.path.expanduser("~/.kaggle/kaggle.json")
    tok = os.path.expanduser("~/.kaggle/access_token")
    has_env = (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) or os.environ.get("KAGGLE_API_TOKEN")
    if not os.path.exists(cred) and not os.path.exists(tok) and not has_env:
        print(f"ERROR: Kaggle API token not found at {cred} or {tok}.")
        print("Download kaggle.json from Kaggle -> Settings -> API -> Create New Token, then save it there.")
        sys.exit(1)


def run_cmd(args):
    """Run a Kaggle CLI command and exit cleanly if it fails."""
    print("Running:", " ".join(args))
    res = subprocess.run(args, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main():
    """Sync code to Kaggle dataset, push notebook for T4 GPU execution, and print output command."""
    check_kaggle_auth()
    ds_dir = os.path.join("kaggle_sync", "dataset")
    kn_dir = os.path.join("kaggle_sync", "kernel")
    for fname in ("courtroom.py", "app.py", "requirements.txt"):
        shutil.copy2(fname, os.path.join(ds_dir, fname))
    for folder in ("configs", "src", "ui"):
        dst = os.path.join(ds_dir, folder)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(folder, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2("N1_Courtroom_Arena.ipynb", os.path.join(kn_dir, "N1_Courtroom_Arena.ipynb"))
    run_cmd([sys.executable, "-m", "kaggle", "datasets", "version", "-p", ds_dir, "-r", "zip", "-m", "Automated update"])
    run_cmd([sys.executable, "-m", "kaggle", "kernels", "push", "-p", kn_dir])
    print("\nPushed to Kaggle! Check status and download results with:")
    print("  kaggle kernels status yashtryinghisbest/n1-courtroom-arena")
    print("  kaggle kernels output yashtryinghisbest/n1-courtroom-arena -p ./results")


if __name__ == "__main__":
    main()
