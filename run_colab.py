import argparse
import os
import re
import subprocess
import sys
import webbrowser


NOTEBOOK_PATH = "N1_Courtroom_Arena.ipynb"


def _run(cmd, capture=True):
    """Run a subprocess command and return CompletedProcess."""
    return subprocess.run(cmd, check=False, text=True, capture_output=capture)


def get_colab_url(notebook_path=NOTEBOOK_PATH):
    """Derive the Google Colab GitHub URL from the local git origin remote and branch."""
    remote = _run(["git", "remote", "get-url", "origin"])
    if remote.returncode != 0:
        raise RuntimeError("Could not read git remote 'origin'.")
    url = remote.stdout.strip()
    m = re.search(r"github\.com[:/]([^/]+)/([^/.]+?)(?:\.git)?$", url)
    if not m:
        raise RuntimeError(f"Unsupported origin remote for Colab GitHub URL: {url}")
    owner, repo = m.group(1), m.group(2)
    br = _run(["git", "branch", "--show-current"])
    branch = br.stdout.strip() if br.returncode == 0 and br.stdout.strip() else "main"
    return f"https://colab.research.google.com/github/{owner}/{repo}/blob/{branch}/{notebook_path}"


def main():
    """Optionally push to GitHub and open the notebook in Google Colab."""
    parser = argparse.ArgumentParser(description="Push to GitHub (optional) and open notebook in Google Colab.")
    parser.add_argument("--push", action="store_true", help="Push current branch to origin before opening Colab.")
    parser.add_argument("--no-open", action="store_true", help="Print the Colab URL without opening a browser.")
    args = parser.parse_args()

    if not os.path.exists(NOTEBOOK_PATH):
        print(f"ERROR: {NOTEBOOK_PATH} not found.")
        sys.exit(1)

    if args.push:
        res = _run(["git", "push", "origin", "HEAD"], capture=False)
        if res.returncode != 0:
            sys.exit(res.returncode)
    else:
        status = _run(["git", "status", "-sb"])
        if status.returncode == 0 and ("[ahead" in status.stdout or len(status.stdout.splitlines()) > 1):
            print("NOTE: You have local uncommitted or unpushed changes. Run with --push after committing so Colab sees them.")

    colab_url = get_colab_url()
    print("Colab URL:", colab_url)
    if not args.no_open:
        webbrowser.open(colab_url)
        print("Opened in browser. Select: Runtime -> Change runtime type -> T4 GPU, then press Ctrl+F9 (Run all).")


if __name__ == "__main__":
    main()
