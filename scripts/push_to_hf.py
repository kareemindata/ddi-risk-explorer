"""Push the v2 model + Space to Hugging Face.

Prereq:  hf auth login --token <YOUR_HF_TOKEN>   (token must have write scope)

Reads from local clones (default: %TEMP%/hf_work/{model,space}) and uploads
the contents of each clone to the corresponding HF repo. Uses the
huggingface_hub Python API rather than `git push`, so the user does not
have to wrestle with git credential helpers.

Usage:
    python scripts/push_to_hf.py                  # push both
    python scripts/push_to_hf.py --only model     # push model repo only
    python scripts/push_to_hf.py --only space     # push Space only
    python scripts/push_to_hf.py --dry-run        # list what would be uploaded
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, whoami

MODEL_REPO = "kareem-khaled/ddi-risk-explorer-gnn"
SPACE_REPO = "kareem-khaled/ddi-risk-explorer"

DEFAULT_WORK_DIR = Path(os.environ.get("HF_WORK_DIR", Path(tempfile.gettempdir()) / "hf_work"))

IGNORE_PATTERNS = [".git/*", ".gitattributes", "*.pyc", "__pycache__/*"]


def _check_auth() -> str:
    try:
        info = whoami()
    except Exception as e:
        sys.exit(
            "Hugging Face auth missing or invalid.\n"
            "Run:  hf auth login --token <YOUR_HF_TOKEN>\n"
            f"(underlying error: {e})"
        )
    return info["name"]


def _push(api: HfApi, repo_id: str, repo_type: str, folder: Path, dry_run: bool, message: str) -> None:
    if not folder.exists():
        sys.exit(f"Local clone not found: {folder}\nClone the repo first or set HF_WORK_DIR.")

    if dry_run:
        print(f"\n[dry-run] would upload {folder}  →  {repo_type}/{repo_id}")
        for p in sorted(folder.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                size_kb = p.stat().st_size / 1024
                print(f"  {p.relative_to(folder)}  ({size_kb:.1f} KB)")
        return

    print(f"\nUploading {folder}  →  {repo_type}/{repo_id}")
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    url = f"https://huggingface.co/{'spaces/' if repo_type == 'space' else ''}{repo_id}"
    print(f"  done · {url}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["model", "space"], help="Push only one of the repos")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR,
                    help=f"Where the local clones live (default: {DEFAULT_WORK_DIR})")
    args = ap.parse_args()

    user = _check_auth()
    print(f"Authenticated as: {user}")

    api = HfApi()

    if args.only in (None, "model"):
        _push(
            api,
            repo_id=MODEL_REPO,
            repo_type="model",
            folder=args.work_dir / "model",
            dry_run=args.dry_run,
            message="v2 checkpoint: GINE + co-attention (test top-1 0.39 -> 0.96)",
        )

    if args.only in (None, "space"):
        _push(
            api,
            repo_id=SPACE_REPO,
            repo_type="space",
            folder=args.work_dir / "space",
            dry_run=args.dry_run,
            message="v2: GINE encoder + bilinear co-attention pair head",
        )


if __name__ == "__main__":
    main()
