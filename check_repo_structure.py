from pathlib import Path
import json
import sys

ROOT = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else Path.cwd()

errors = []
warnings = []
passed = []

critical_required_dirs = [
    ".claude",
    ".claude/skills",
    ".claude/skills/system",
    ".claude/skills/engineering",
    ".claude/skills/ml",
    ".claude/skills/research",
    ".claude/skills/product",
    ".claude/skills/workflow",
    "docs",
    "notebooks",
    "references",
    "references/papers",
    "references/context",
    "data",
    "src",
    "src/ddi_risk_explorer",
]

critical_required_files = [
    "CLAUDE.md",
    "docs/ARCHITECTURE.md",
    "docs/DECISIONS.md",
    "docs/EVAL_PLAN.md",
    "docs/MODEL_CARD.md",
    "docs/PRODUCT_SPEC.md",
    "docs/TASKS.md",
]

required_skill_files = {
    "system": [
        "identity.md",
        "principles.md",
        "constraints.md",
    ],
    "engineering": [
        "coding.md",
        "debugging.md",
        "refactoring.md",
        "architecture.md",
    ],
    "ml": [
        "modeling.md",
        "evaluation.md",
        "data.md",
        "deployment.md",
    ],
    "research": [
        "papers.md",
        "reproduction.md",
        "gaps.md",
    ],
    "product": [
        "demos.md",
        "ux.md",
    ],
    "workflow": [
        "planning.md",
        "execution.md",
        "review.md",
    ],
}

recommended_dirs = [
    "artifacts",
    "artifacts/checkpoints",
    "artifacts/metrics",
    "artifacts/figures",
    "artifacts/sample_predictions",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "scripts",
    "tests",
    "deployment",
    "src/ddi_risk_explorer/data",
    "src/ddi_risk_explorer/features",
    "src/ddi_risk_explorer/models",
    "src/ddi_risk_explorer/training",
    "src/ddi_risk_explorer/inference",
    "src/ddi_risk_explorer/api",
    "src/ddi_risk_explorer/demo",
]

recommended_files = [
    "README.md",
    ".gitignore",
    "requirements.txt",
    "pyproject.toml",
    "Makefile",
    ".env.example",
    "notebooks/01_eda_drugbank.ipynb",
    "src/ddi_risk_explorer/__init__.py",
    "src/ddi_risk_explorer/config.py",
]

legacy_conflicts = [
    {
        "legacy": "Paper",
        "canonical": "references",
        "message": "Rename 'Paper' to 'references'. Put the research paper PDF inside references/papers/.",
    },
    {
        "legacy": "outputs",
        "canonical": "artifacts",
        "message": "Rename 'outputs' to 'artifacts'.",
    },
    {
        "legacy": "docs/CLAUDE.md",
        "canonical": "CLAUDE.md",
        "message": "Keep CLAUDE.md only in the repo root, not inside docs/.",
    },
    {
        "legacy": "notebooks/Paper.ipynb",
        "canonical": "notebooks/01_eda_drugbank.ipynb",
        "message": "Rename notebooks/Paper.ipynb to notebooks/01_eda_drugbank.ipynb.",
    },
]

allowed_docs_files = {
    "ARCHITECTURE.md",
    "DECISIONS.md",
    "EVAL_PLAN.md",
    "MODEL_CARD.md",
    "PRODUCT_SPEC.md",
    "TASKS.md",
    "AUDIT.md",
    "GAP_ANALYSIS.md",
    "MVP_PLAN.md",
    "REPO_RESTRUCTURE_PLAN.md",
}

allowed_root_markdown = {
    "CLAUDE.md",
    "README.md",
}

def rel(path_obj):
    return str(path_obj.relative_to(ROOT)).replace("\\", "/")

def mark_pass(message):
    passed.append(message)

def mark_error(message):
    errors.append(message)

def mark_warning(message):
    warnings.append(message)

def require_dir(path_str):
    path_obj = ROOT / path_str
    if path_obj.is_dir():
        mark_pass(f"Directory exists: {path_str}")
    else:
        mark_error(f"Missing required directory: {path_str}")

def require_file(path_str):
    path_obj = ROOT / path_str
    if path_obj.is_file():
        mark_pass(f"File exists: {path_str}")
    else:
        mark_error(f"Missing required file: {path_str}")

def recommend_dir(path_str):
    path_obj = ROOT / path_str
    if path_obj.is_dir():
        mark_pass(f"Recommended directory exists: {path_str}")
    else:
        mark_warning(f"Missing recommended directory: {path_str}")

def recommend_file(path_str):
    path_obj = ROOT / path_str
    if path_obj.is_file():
        mark_pass(f"Recommended file exists: {path_str}")
    else:
        mark_warning(f"Missing recommended file: {path_str}")

def any_pdf_in(folder_str):
    folder = ROOT / folder_str
    if not folder.is_dir():
        mark_error(f"Missing required directory for PDFs: {folder_str}")
        return
    pdfs = sorted(folder.glob("*.pdf"))
    if pdfs:
        mark_pass(f"Found paper PDF(s) in {folder_str}: {', '.join(p.name for p in pdfs)}")
    else:
        mark_error(f"No PDF found in {folder_str}. Put the paper PDF there.")

def check_legacy_conflicts():
    for item in legacy_conflicts:
        legacy_path = ROOT / item["legacy"]
        canonical_path = ROOT / item["canonical"] if item["canonical"] else None

        if legacy_path.exists():
            if canonical_path is not None and canonical_path.exists():
                mark_warning(
                    f"Legacy path still exists alongside canonical path: {item['legacy']} -> {item['canonical']}. "
                    f"Remove the legacy path. {item['message']}"
                )
            else:
                mark_error(
                    f"Legacy path found: {item['legacy']}. {item['message']}"
                )

def check_docs_folder():
    docs_dir = ROOT / "docs"
    if not docs_dir.is_dir():
        return

    files = [p for p in docs_dir.iterdir() if p.is_file()]
    md_files = [p.name for p in files if p.suffix.lower() == ".md"]
    non_md_files = [p.name for p in files if p.suffix.lower() != ".md"]

    for name in non_md_files:
        mark_error(f"Non-Markdown file found in docs/: {name}. Keep docs/ Markdown-only.")

    missing_docs = sorted(allowed_docs_files.intersection({
        "ARCHITECTURE.md",
        "DECISIONS.md",
        "EVAL_PLAN.md",
        "MODEL_CARD.md",
        "PRODUCT_SPEC.md",
        "TASKS.md",
    }) - set(md_files))
    for name in missing_docs:
        mark_error(f"Missing required docs file: docs/{name}")

    unexpected_md = sorted(set(md_files) - allowed_docs_files)
    for name in unexpected_md:
        mark_warning(f"Unexpected Markdown file in docs/: {name}")

    stem_map = {}
    for p in files:
        stem_map.setdefault(p.stem.casefold(), []).append(p.name)

    for stem, names in stem_map.items():
        if len(names) > 1:
            mark_error(f"Duplicate docs file stem detected in docs/: {', '.join(sorted(names))}")

def check_root_markdown():
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix.lower() == ".md" and p.name not in allowed_root_markdown:
            mark_warning(
                f"Markdown file in root that should probably live elsewhere: {p.name}"
            )

def check_skills():
    base = ROOT / ".claude" / "skills"
    if not base.is_dir():
        return

    for group, filenames in required_skill_files.items():
        group_dir = base / group
        if not group_dir.is_dir():
            mark_error(f"Missing skills subfolder: .claude/skills/{group}")
            continue

        for filename in filenames:
            file_path = group_dir / filename
            if file_path.is_file():
                mark_pass(f"Skill file exists: {rel(file_path)}")
            else:
                mark_error(f"Missing skill file: {rel(file_path)}")

def check_src_scaffold():
    package_root = ROOT / "src" / "ddi_risk_explorer"
    if not package_root.is_dir():
        return

    recommended_subdirs = [
        "data",
        "features",
        "models",
        "training",
        "inference",
        "api",
        "demo",
    ]
    for subdir in recommended_subdirs:
        path_obj = package_root / subdir
        if path_obj.is_dir():
            mark_pass(f"Package subdirectory exists: {rel(path_obj)}")
        else:
            mark_warning(f"Missing package subdirectory: {rel(path_obj)}")

def check_notebooks():
    notebooks_dir = ROOT / "notebooks"
    if not notebooks_dir.is_dir():
        return

    ipynbs = sorted(notebooks_dir.glob("*.ipynb"))
    if not ipynbs:
        mark_error("No notebooks found in notebooks/.")
        return

    mark_pass(f"Notebook(s) found: {', '.join(p.name for p in ipynbs)}")

def check_root():
    if not ROOT.exists():
        mark_error(f"Root path does not exist: {ROOT}")

for directory in critical_required_dirs:
    require_dir(directory)

for file_path in critical_required_files:
    require_file(file_path)

for directory in recommended_dirs:
    recommend_dir(directory)

for file_path in recommended_files:
    recommend_file(file_path)

check_root()
check_legacy_conflicts()
check_docs_folder()
check_root_markdown()
check_skills()
check_src_scaffold()
check_notebooks()
any_pdf_in("references/papers")

ready_for_claude = len(errors) == 0

report = {
    "repo_root": str(ROOT),
    "ready_for_claude": ready_for_claude,
    "error_count": len(errors),
    "warning_count": len(warnings),
    "passed_count": len(passed),
    "errors": errors,
    "warnings": warnings,
    "passed": passed,
}

report_path = ROOT / "structure_check_report.json"
report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

print("=" * 88)
print(f"REPO ROOT: {ROOT}")
print(f"READY_FOR_CLAUDE = {ready_for_claude}")
print(f"ERRORS   = {len(errors)}")
print(f"WARNINGS = {len(warnings)}")
print(f"REPORT   = {report_path}")
print("=" * 88)

if errors:
    print("\n[ERRORS]")
    for i, item in enumerate(errors, start=1):
        print(f"{i}. {item}")

if warnings:
    print("\n[WARNINGS]")
    for i, item in enumerate(warnings, start=1):
        print(f"{i}. {item}")

if passed:
    print("\n[PASS]")
    for i, item in enumerate(passed, start=1):
        print(f"{i}. {item}")

sys.exit(0 if ready_for_claude else 1)