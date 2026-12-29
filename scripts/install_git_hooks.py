#!/usr/bin/env python3
"""
Install Git Pre-Commit Hook for MGT PINN-DAE
Configures Git to run the automated CI smoke test suite on every 'git commit'.
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = PROJECT_ROOT / ".git" / "hooks"
PRE_COMMIT_FILE = HOOKS_DIR / "pre-commit"

HOOK_CONTENT = """#!/bin/sh
# Auto-generated Git Pre-Commit Hook for MGT PINN-DAE
echo "[*] Running MGT PINN-DAE Pre-Commit Smoke Tests..."

# Execute smoke test script with active/system python
if command -v python3 >/dev/null 2>&1; then
    PY_CMD="python3"
elif command -v python >/dev/null 2>&1; then
    PY_CMD="python"
elif [ -f "E:/MGT_PINN/.venv_cuda/Scripts/python.exe" ]; then
    PY_CMD="E:/MGT_PINN/.venv_cuda/Scripts/python.exe"
else
    echo "[!] No python interpreter found. Skipping smoke test."
    exit 0
fi

$PY_CMD scripts/run_smoke_test.py
RESULT=$?

if [ $RESULT -ne 0 ]; then
    echo "[!] Pre-commit smoke test failed! Commit rejected."
    echo "[!] Fix the failing unit tests or physics residual checks before committing."
    exit 1
fi

echo "[+] Pre-commit smoke test passed cleanly."
exit 0
"""

def install_hook():
    if not (PROJECT_ROOT / ".git").exists():
        print("[!] .git directory not found. Please run 'git init' first.")
        return 1
    
    HOOKS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PRE_COMMIT_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write(HOOK_CONTENT)
    
    # Make executable if on POSIX
    try:
        os.chmod(PRE_COMMIT_FILE, 0o755)
    except Exception:
        pass
    
    print(f"[+] Successfully installed pre-commit hook at: {PRE_COMMIT_FILE}")
    return 0

if __name__ == "__main__":
    sys.exit(install_hook())
