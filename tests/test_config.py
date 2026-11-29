
from lablens.config import (
    PROJECT_ROOT,
    DATA_DIR,
    FDA_DIR,
    SOURCE_MANIFEST_PATH,
)


def test_project_root():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()


def test_data_path():
    assert DATA_DIR == PROJECT_ROOT / "data"


def test_fda_path():
    assert FDA_DIR == DATA_DIR / "raw" / "external" / "fda"


def test_manifest_path():
    assert SOURCE_MANIFEST_PATH == (
        DATA_DIR / "manifests" / "sources.jsonl"
    )
