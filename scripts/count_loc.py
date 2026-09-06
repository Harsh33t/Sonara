import os
from collections import defaultdict
from pathlib import Path

EXCLUDE_DIRS = {
    ".venv", "venv", "node_modules", "dist", ".git", "__pycache__",
    ".idea", ".vscode", ".agent", ".agents", "data", "models_store",
    "certs", "brain", "build", ".gemini", "graphify-out", "coverage", ".pytest_cache",
}

EXT_MAP = {
    ".py": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (React)",
    ".js": "JavaScript",
    ".jsx": "JavaScript (React)",
    ".css": "CSS",
    ".html": "HTML",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".md": "Markdown",
    ".sh": "Shell",
    ".ps1": "PowerShell",
    ".toml": "TOML",
    ".sql": "SQL",
}

stats = defaultdict(lambda: {"files": 0, "code": 0, "comment": 0, "blank": 0, "total": 0})
folder_stats = defaultdict(lambda: {"files": 0, "total": 0, "code": 0})

root = Path(".")

for dirpath, _dirnames, filenames in os.walk("."):
    parts = Path(dirpath).parts
    if any(p in EXCLUDE_DIRS for p in parts):
        continue

    rel = Path(dirpath).relative_to(".")
    rel_parts = rel.parts
    top_folder = rel_parts[0] if rel_parts else "root"

    for f in filenames:
        p = Path(dirpath) / f
        ext = p.suffix.lower()
        if ext not in EXT_MAP:
            continue

        lang = EXT_MAP[ext]
        try:
            with open(p, encoding="utf-8", errors="ignore") as fp:
                lines = fp.readlines()
        except Exception:
            continue

        n_total = len(lines)
        n_blank = sum(1 for line in lines if not line.strip())

        # simple heuristic for comments
        if lang in ("Python", "YAML", "Shell", "PowerShell", "TOML"):
            n_comment = sum(1 for line in lines if line.strip().startswith("#"))
        elif lang in ("TypeScript", "TypeScript (React)", "JavaScript", "JavaScript (React)", "CSS"):
            n_comment = sum(1 for line in lines if line.strip().startswith(("//", "/*", "*")))
        elif lang in ("HTML", "Markdown"):
            n_comment = sum(1 for line in lines if line.strip().startswith("<!--"))
        else:
            n_comment = 0

        n_code = n_total - n_blank - n_comment

        stats[lang]["files"] += 1
        stats[lang]["total"] += n_total
        stats[lang]["code"] += n_code
        stats[lang]["comment"] += n_comment
        stats[lang]["blank"] += n_blank

        folder_stats[top_folder]["files"] += 1
        folder_stats[top_folder]["total"] += n_total
        folder_stats[top_folder]["code"] += n_code

print("=== BREAKDOWN BY LANGUAGE ===")
total_files = sum(s["files"] for s in stats.values())
total_code = sum(s["code"] for s in stats.values())
total_comment = sum(s["comment"] for s in stats.values())
total_blank = sum(s["blank"] for s in stats.values())
total_lines = sum(s["total"] for s in stats.values())

print("| Language | Files | Code Lines | Comment Lines | Blank Lines | Total Lines |")
print("|---|---|---|---|---|---|")
for lang, s in sorted(stats.items(), key=lambda x: x[1]["total"], reverse=True):
    print(f"| {lang} | {s['files']} | {s['code']:,} | {s['comment']:,} | {s['blank']:,} | {s['total']:,} |")
print(f"| **TOTAL** | **{total_files}** | **{total_code:,}** | **{total_comment:,}** | **{total_blank:,}** | **{total_lines:,}** |")

print("\n=== BREAKDOWN BY TOP-LEVEL FOLDER ===")
print("| Folder | Files | Code Lines | Total Lines |")
print("|---|---|---|---|")
for f, s in sorted(folder_stats.items(), key=lambda x: x[1]["total"], reverse=True):
    print(f"| {f} | {s['files']} | {s['code']:,} | {s['total']:,} |")
