"""The pages of the results site. Each module builds one page from the published results;
PAGES maps a page's address to its builder (the top bar lists them in layout.NAV)."""

from src.app.pages import beyond_retrieval, chunk_types, judge_checks, method, models, overview, pipeline_run

PAGES = {
    "/": overview.build,
    "/chunks": chunk_types.build,
    "/beyond": beyond_retrieval.build,
    "/models": models.build,
    "/judge": judge_checks.build,
    "/method": method.build,
    "/pipeline": pipeline_run.build,
}


def render(path, results):
    """The HTML of the page at this address, or None when there is no such page."""
    if path == "/index.html":
        path = "/"
    builder = PAGES.get(path)
    if builder is None:
        return None
    return builder(results)
