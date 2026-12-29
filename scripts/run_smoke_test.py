#!/usr/bin/env python3
"""
Automated CI Smoke Test Runner for MGT PINN-DAE
Executes the full test suite and verifies thermodynamic & residual consistency.
Can be executed standalone or automatically triggered via Git pre-commit hooks.
"""

import os
import sys
import time
import unittest
from pathlib import Path

# Add project root to path and ensure working directory is project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_smoke_tests() -> int:
    print("=" * 72)
    print("MGT PINN-DAE Automated CI Smoke Test Runner")
    print(f"Working Directory: {PROJECT_ROOT}")
    print(f"Python Runtime:    {sys.version}")
    print("=" * 72)

    start_time = time.time()
    
    # Discover all tests in tests/ directory
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(PROJECT_ROOT / "tests"), pattern="test_*.py")
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    elapsed = time.time() - start_time
    print("-" * 72)
    print(f"Smoke Test Summary:")
    print(f"  Tests Run:     {result.testsRun}")
    print(f"  Failures:      {len(result.failures)}")
    print(f"  Errors:        {len(result.errors)}")
    print(f"  Execution Time:{elapsed:.2f} s")
    print("=" * 72)
    
    if result.wasSuccessful():
        print("[SUCCESS] All CI smoke tests passed! Ready to commit / push.")
        return 0
    else:
        print("[FAILURE] Smoke tests failed. Fix errors before proceeding.")
        return 1

if __name__ == "__main__":
    sys.exit(run_smoke_tests())
