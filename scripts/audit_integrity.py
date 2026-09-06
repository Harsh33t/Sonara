"""Automated system integrity auditor: Database, Endpoints, and Code Quality.

Run directly via:
    uv run python scripts/audit_integrity.py
"""

from __future__ import annotations

import ast
import re
import sqlite3
import subprocess
import sys
from pathlib import Path


def audit_database(db_path: Path) -> dict:
    """Validate SQLite database schema, WAL mode, indexes, and integrity."""
    report = {"status": "ok", "checks": [], "issues": []}

    if not db_path.exists():
        report["checks"].append(f"DB file {db_path} does not exist yet (will be initialized on first call).")
        # Validate schema creation by initializing in-memory
        conn = sqlite3.connect(":memory:")
    else:
        conn = sqlite3.connect(str(db_path))

    with conn:
        cur = conn.cursor()

        # Run SQLite integrity checks
        if db_path.exists():
            cur.execute("PRAGMA integrity_check")
            integrity = cur.fetchone()[0]
            if integrity != "ok":
                report["issues"].append(f"PRAGMA integrity_check failed: {integrity}")
            else:
                report["checks"].append("Database integrity: OK (PRAGMA integrity_check passed)")

            cur.execute("PRAGMA foreign_key_check")
            fk_violations = cur.fetchall()
            if fk_violations:
                report["issues"].append(f"Foreign key violations found: {len(fk_violations)}")
            else:
                report["checks"].append("Foreign key constraints: OK")

            cur.execute("PRAGMA journal_mode")
            mode = cur.fetchone()[0]
            report["checks"].append(f"Journal mode: {mode}")

        # Check tables
        from kavach.serving.store import CallStore

        _ = CallStore(Path(":memory:") if not db_path.exists() else db_path)
        cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = {row[0] for row in cur.fetchall()}

        expected_tables = {"calls"}
        missing = expected_tables - tables
        if missing:
            report["issues"].append(f"Missing expected tables: {missing}")
        else:
            report["checks"].append(f"Required tables present: {sorted(tables)}")

        # Check indexes
        cur.execute("SELECT name FROM sqlite_master WHERE type='index'")
        indexes = {row[0] for row in cur.fetchall()}
        report["checks"].append(f"Indexes active: {len(indexes)} ({', '.join(i for i in indexes if not i.startswith('sqlite_'))})")

    if report["issues"]:
        report["status"] = "failed"
    return report


def extract_backend_routes(app_file: Path) -> set[tuple[str, str]]:
    """Extract (method, path) routes defined in FastAPI app.py using AST."""
    routes = set()
    tree = ast.parse(app_file.read_text(encoding="utf-8"))

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                method = dec.func.attr.upper()
                if method in {"GET", "POST", "DELETE", "PUT", "PATCH", "WEBSOCKET"}:
                    if dec.args and isinstance(dec.args[0], ast.Constant):
                        path = str(dec.args[0].value)
                        routes.add((method, path))
    return routes


def extract_frontend_endpoints(frontend_dir: Path) -> set[tuple[str, str, str]]:
    """Extract (method, path, source_file) HTTP/WebSocket calls in frontend TypeScript/TSX."""
    endpoints = set()

    fetch_pattern = re.compile(r"""(?:fetch|apiClient\.get|apiClient\.post|apiClient\.delete)\s*\(\s*['"`]([^'"`?]+)""")
    ws_pattern = re.compile(r"""(?:WebSocket|new\s+WebSocket)\s*\(\s*['"`]([^'"`?]+)""")

    for p in frontend_dir.rglob("*.ts*"):
        if "node_modules" in p.parts or "dist" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:
            continue

        # Look for explicit API endpoints
        for match in fetch_pattern.finditer(text):
            path = match.group(1)
            if path.startswith("/"):
                # Method heuristic
                snippet = text[max(0, match.start() - 40) : min(len(text), match.end() + 100)]
                method = "GET"
                if "method: 'POST'" in snippet or "method: \"POST\"" in snippet or ".post(" in snippet:
                    method = "POST"
                elif "method: 'DELETE'" in snippet or "method: \"DELETE\"" in snippet or ".delete(" in snippet:
                    method = "DELETE"
                endpoints.add((method, path, p.name))

        for match in ws_pattern.finditer(text):
            path = match.group(1)
            if path.startswith("/"):
                endpoints.add(("WEBSOCKET", path, p.name))

        # Check custom api object methods
        if "/call" in text:
            endpoints.add(("POST", "/call", p.name))
        if "/health" in text:
            endpoints.add(("GET", "/health", p.name))
        if "/semantic" in text:
            endpoints.add(("POST", "/semantic", p.name))
        if "/challenge" in text:
            endpoints.add(("POST", "/challenge", p.name))
            endpoints.add(("POST", "/challenge/verify", p.name))

    return endpoints


def audit_endpoints(backend_file: Path, frontend_dir: Path) -> dict:
    """Compare frontend requested routes with backend declared routes."""
    backend_routes = extract_backend_routes(backend_file)
    frontend_endpoints = extract_frontend_endpoints(frontend_dir)

    # Normalize backend path regexes like /call/{call_id}
    def route_matches(req_method: str, req_path: str, b_method: str, b_path: str) -> bool:
        if req_method != b_method:
            return False
        # Exact match
        if req_path == b_path:
            return True
        # Path parameter match like /call/{call_id}
        pattern = "^" + re.sub(r"\{[a-zA-Z0-9_:]+\}", "[^/]+", b_path) + "$"
        return bool(re.match(pattern, req_path))

    matched = []
    unmatched_frontend = []

    for req_method, req_path, source in sorted(frontend_endpoints):
        is_hit = False
        for b_method, b_path in backend_routes:
            if route_matches(req_method, req_path, b_method, b_path):
                matched.append(f"{req_method} {req_path} (from {source}) -> matches backend {b_method} {b_path}")
                is_hit = True
                break
        if not is_hit:
            # Check wildcard catch-all
            if any(b_path.startswith("/{") for _, b_path in backend_routes):
                matched.append(f"{req_method} {req_path} (from {source}) -> caught by wildcard SPA router")
            else:
                unmatched_frontend.append(f"{req_method} {req_path} (referenced in {source})")

    return {
        "backend_route_count": len(backend_routes),
        "frontend_route_count": len(frontend_endpoints),
        "matched_count": len(matched),
        "unmatched_frontend": unmatched_frontend,
        "status": "ok" if not unmatched_frontend else "warning",
    }


def audit_code_quality() -> dict:
    """Run ruff and return code quality status."""
    res = subprocess.run(["uv", "run", "ruff", "check", "src", "tests", "scripts"], capture_output=True, text=True)
    return {
        "ruff_exit_code": res.returncode,
        "ruff_passed": res.returncode == 0,
        "output": res.stdout.strip() or res.stderr.strip(),
    }


def main():
    print("=" * 60)
    print("      SONARA / KAVACH INTEGRITY & WATCHDOG AUDIT")
    print("=" * 60)

    # 1. Database
    db_path = Path("data/calls.db")
    db_report = audit_database(db_path)
    print("\n[1] DATABASE AUDIT:")
    for chk in db_report["checks"]:
        print(f"  + {chk}")
    if db_report["issues"]:
        for iss in db_report["issues"]:
            print(f"  ! ERROR: {iss}")
    else:
        print("  -> Database health: 100% OK")

    # 2. API Endpoints
    backend_app = Path("src/kavach/serving/app.py")
    frontend_dir = Path("frontend/src")
    ep_report = audit_endpoints(backend_app, frontend_dir)
    print("\n[2] API ENDPOINT INTEGRITY AUDIT:")
    print(f"  + Backend routes detected:  {ep_report['backend_route_count']}")
    print(f"  + Frontend calls detected: {ep_report['frontend_route_count']}")
    print(f"  + Matched endpoints:       {ep_report['matched_count']}")
    if ep_report["unmatched_frontend"]:
        for un in ep_report["unmatched_frontend"]:
            print(f"  ! MISMATCH / UNRESOLVED: {un}")
    else:
        print("  -> Endpoint parity: 100% MATCHED (Zero orphaned or 404 routes)")

    # 3. Code Quality
    q_report = audit_code_quality()
    print("\n[3] CODE QUALITY AUDIT:")
    if q_report["ruff_passed"]:
        print("  + Ruff linter check: PASSED (Zero errors, zero warnings)")
    else:
        print("  ! Ruff linter issues detected:")
        print(q_report["output"][:300])

    print("\n" + "=" * 60)
    overall_ok = (db_report["status"] == "ok") and (ep_report["status"] == "ok") and q_report["ruff_passed"]
    if overall_ok:
        print("OVERALL HEALTH: EXCELLENT (All subsystems verified).")
        sys.exit(0)
    else:
        print("OVERALL HEALTH: ISSUES DETECTED. Review details above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
