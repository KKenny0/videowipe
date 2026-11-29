import re
import shutil
import subprocess
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from videowipe.server.app import WEB_INDEX, create_app

STATIC = WEB_INDEX.parent / "static"
JAVASCRIPT = {"text/javascript", "application/javascript"}
ASSET_TYPES = {
    "logo.png": {"image/png"},
    "styles.css": {"text/css"},
    "api.js": JAVASCRIPT,
    "store.js": JAVASCRIPT,
    "geometry.js": JAVASCRIPT,
    "workspace.js": JAVASCRIPT,
}
DOM_ID = re.compile(r"""(?:\$|\bgetElementById)\s*\(\s*(['"])([^'"]+)\1\s*\)""")
LOCAL_IMPORT = re.compile(r"""^\s*import\s+[^;]*?\bfrom\s*(['"])(\./[^'"]+)\1""", re.MULTILINE)


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids = set()
        self.assets = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            assert attrs["id"] not in self.ids, f"duplicate ID {attrs['id']}"
            self.ids.add(attrs["id"])
        if tag == "link":
            self.assets.add((tag, attrs.get("rel"), attrs.get("href")))
        elif tag in {"img", "script"}:
            self.assets.add((tag, attrs.get("type"), attrs.get("src")))


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        yield client


def test_served_index_links_local_assets(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == "text/html"
    assert response.content == WEB_INDEX.read_bytes()
    assert "data:image/png;base64" not in response.text
    assert {
        ("link", "icon", "/static/logo.png"),
        ("img", None, "/static/logo.png"),
        ("link", "stylesheet", "/static/styles.css"),
        ("script", "module", "/static/workspace.js"),
    }.issubset(Page(response.text).assets)


@pytest.mark.parametrize("name, media_types", ASSET_TYPES.items())
def test_static_assets_are_served(client, name, media_types):
    response = client.get(f"/static/{name}")
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] in media_types
    assert response.content
    assert response.content == (STATIC / name).read_bytes()


@pytest.mark.parametrize("path", ["/static/../__init__.py", "/static/%2e%2e/index.html"])
def test_static_paths_cannot_escape_the_mount(client, path):
    assert client.get(path).status_code == 404


def test_javascript_dom_ids_and_imports_exist():
    page = Page(WEB_INDEX.read_text(encoding="utf-8"))
    for module in sorted(STATIC.glob("*.js")):
        source = module.read_text(encoding="utf-8")
        missing_ids = {element_id for _, element_id in DOM_ID.findall(source)} - page.ids
        assert not missing_ids, f"{module.name} references missing IDs: {sorted(missing_ids)}"
        for _, target in LOCAL_IMPORT.findall(source):
            assert (module.parent / target).is_file(), f"{module.name} imports missing file: {target}"


@pytest.mark.skipif(not shutil.which("node"), reason="node unavailable; DOM and import checks still run")
@pytest.mark.parametrize("name", [name for name in ASSET_TYPES if name.endswith(".js")])
def test_javascript_module_syntax(name):
    module = STATIC / name
    result = subprocess.run(
        ["node", "--input-type=module", "--check"],
        input=module.read_text(encoding="utf-8"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, f"{name}: {result.stderr}"
