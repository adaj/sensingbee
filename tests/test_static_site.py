"""Tests for the static GitHub Pages bundle builder and hybrid CORS support."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from sensingbee.api.app import app
from sensingbee.schemas import DatasetSummary, ExperimentResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_static_site_quick(tmp_path: Path) -> None:
    out_dir = tmp_path / "site"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "build_static_site.py"),
        "--out",
        str(out_dir),
        "--quick",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Static GitHub Pages site built" in proc.stdout

    # Core static files + .nojekyll
    assert (out_dir / ".nojekyll").exists()
    assert (out_dir / "index.html").exists()
    assert (out_dir / "api.js").exists()
    assert (out_dir / "app.js").exists()

    # Relative paths rewritten so /sensingbee/ subpath on GitHub Pages works
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert 'href="./styles.css"' in html
    assert 'src="./app.js"' in html
    assert "/static/" not in html

    # Manifest and precomputed experiment JSONs validate against Pydantic schemas
    manifest = json.loads((out_dir / "static-data" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "static"
    DatasetSummary.model_validate(manifest["dataset"])
    assert len(manifest["experiments"]) == 2

    for entry in manifest["experiments"]:
        payload = json.loads((out_dir / "static-data" / entry["file"]).read_text(encoding="utf-8"))
        res = ExperimentResult.model_validate(payload)
        assert res.spec.target_variable == entry["target_variable"]
        assert len(res.grid_predictions) > 0
        assert len(res.geo_ablation) == 4


def test_fastapi_cors_allows_github_pages() -> None:
    client = TestClient(app)
    resp = client.get("/api/health", headers={"Origin": "https://adaj.github.io"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") in {"*", "https://adaj.github.io"}
