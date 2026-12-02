from pathlib import Path

from reva_diff.compatibility import resolve_artifact, verify_source_migration

PACKAGE = Path(__file__).resolve().parents[1]
BACKEND = PACKAGE
