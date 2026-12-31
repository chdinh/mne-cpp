#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# @since    3.0.0
# @date     December, 2026
# @brief    Launch the browser builds in a test MCP Apps host with no external requests.
"""Exercise the MCP Apps launcher against a local build using the CI browser's isolation headers.

The host frame receives the bundled view as srcdoc. Playwright serves every application request from
the build folder, even though the view selects its fixed nightly URL. This checks embedded execution,
not deployment of GitHub Pages or its service worker.
"""

from __future__ import annotations

import argparse
import hashlib
import mimetypes
import struct
from pathlib import Path

from playwright.sync_api import sync_playwright

PAGES = ("mne_analyze", "mne_browse", "mne_inspect", "mne_anonymize_gui")
HOST = "https://host.invalid/"
NIGHTLY = "https://mne-cpp.github.io/wasm/dev/"
ISOLATION = {
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Cross-Origin-Resource-Policy": "cross-origin",
}
HOST_HTML = """<!doctype html><meta charset="utf-8">
<style>body{margin:0}iframe{display:block;width:100%;border:0}</style>
<iframe id="app" allow="cross-origin-isolated"></iframe>
<script>
const frame = document.getElementById("app");
window.links = [];
window.addEventListener("message", event => {
  const m = event.data;
  if (event.source !== frame.contentWindow || m?.jsonrpc !== "2.0") return;
  const post = data => event.source.postMessage({jsonrpc:"2.0", ...data}, "*");
  if (m.method === "ui/initialize") {
    const hostCapabilities = mode === "text" ? {} : {openLinks:{}};
    post({id:m.id, result:{hostCapabilities, protocolVersion:"2026-01-26"}});
  } else if (m.method === "ui/notifications/initialized") {
    // A view should derive the address from the selected application and ignore this URL.
    const structuredContent = {application, url:"https://other.invalid/?private-path"};
    post({method:"ui/notifications/tool-result", params:{structuredContent, content:[]}});
  } else if (m.method === "ui/notifications/size-changed") {
    frame.style.height = m.params.height + "px";
  } else if (m.method === "ui/open-link") {
    window.links.push(m.params.url);
    post({id:m.id, result:{isError:mode === "denied"}});
  } else if (m.id === 99 && !m.method) {
    document.title = "Closed";
  }
});
</script>"""


def run_command(page, name: str) -> None:
    page.keyboard.press("Control+K")
    page.wait_for_timeout(500)
    page.keyboard.type(name)
    page.wait_for_timeout(500)
    page.keyboard.press("Enter")


def check_event_export(page, frame, screenshots: Path) -> None:
    """Cancel, correct an invalid path, then verify every event from sample_audvis_trunc_raw.fif."""
    downloads = []
    page.on("download", lambda item: downloads.append(item.suggested_filename))
    dialog = frame.get_by_role("dialog")
    run_command(page, "browse.events.save")
    dialog.wait_for(timeout=15000)
    page.keyboard.press("Escape")
    dialog.wait_for(state="hidden", timeout=5000)
    frame.wait_for_function("document.activeElement === document.getElementById('canvas')", timeout=5000)
    run_command(page, "browse.events.save")
    filename = dialog.get_by_label("File name")
    filename.fill("../private-eve.fif")
    page.keyboard.press("Enter")
    dialog.locator('[aria-invalid="true"]').wait_for(timeout=5000)
    assert not downloads
    filename.fill("sample-eve.fif")
    dialog.screenshot(path=screenshots / "mne_browse-download.png")
    with page.expect_download(timeout=15000) as downloaded:
        dialog.get_by_role("button", name="Download").click()
    data = downloaded.value.path().read_bytes()
    assert downloads == ["sample-eve.fif"]

    # MNE-Python mne.find_events(raw, stim_channel="STI 014"). All preceding trigger values are zero.
    reference = [
        (13988, 2), (14172, 3), (14385, 1), (14609, 4), (14826, 2), (15012, 3), (15225, 1), (15419, 4),
        (15620, 2), (15832, 3), (16050, 1), (16259, 4), (16467, 2), (16662, 3), (16856, 1), (17044, 5),
        (17266, 2), (17324, 32), (17478, 3), (17714, 1), (17925, 4), (18105, 2), (18288, 3), (18503, 1), (18730, 4),
    ]
    # FIFF_MNE_EVENT_LIST, FIFFT_INT, byte count and sequential next tag, followed by big-endian triples.
    payload = b"".join(struct.pack(">iii", sample, 0, code) for sample, code in reference)
    assert data.count(struct.pack(">iiii", 3561, 3, len(payload), 0) + payload) == 1


def exercise(browser, view: str, folder: Path, screenshots: Path, name: str, mode: str, sample: Path | None) -> None:
    context = browser.new_context(viewport={"width": 1500, "height": 1140}, service_workers="block")
    page = context.new_page()
    requests, failures = [], []
    expected = f"{NIGHTLY}{name}.html"
    assets = {NIGHTLY + path.name: path for path in folder.iterdir() if path.is_file() and not path.is_symlink()}

    def intercept(route) -> None:
        request = route.request
        if request.url == HOST and request.is_navigation_request():
            headers = ISOLATION if mode == "isolated" else {}
            route.fulfill(content_type="text/html; charset=utf-8", headers=headers, body=HOST_HTML)
            return
        requests.append(request.url)
        path = assets.get(request.url)
        if path is None or request.method != "GET":
            failures.append(f"unexpected request {request.method} {request.url}")
            route.abort()
            return
        if request.url == expected and request.headers.get("referer"):
            failures.append("launcher sent the host address")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        route.fulfill(path=path, content_type=mime, headers=ISOLATION)

    context.route("**/*", intercept)
    page.on("pageerror", lambda error: failures.append(str(error)))
    page.on("console", lambda msg: failures.append(msg.text) if msg.type == "error" else None)
    try:
        page.goto(HOST)
        page.evaluate("""({view, mode, name}) => {
            window.mode = mode;
            window.application = name;
            document.getElementById("app").srcdoc = view;
        }""", {"view": view, "mode": mode, "name": name})
        launcher = page.frame_locator("#app")
        launcher.locator("#controls").wait_for(timeout=10000)
        assert not requests and not page.evaluate("window.links"), "loaded the application before a user action"
        assert launcher.locator("#embed").is_visible() == (mode == "isolated")
        assert launcher.locator("#open").is_visible() == (mode != "text")
        if mode == "isolated":
            with page.expect_event("framenavigated", predicate=lambda child: child.url == expected, timeout=15000) as opened:
                launcher.locator("#embed").click()
            frame = opened.value
            frame.wait_for_function("window.crossOriginIsolated && window.mneFirstFrame === true", timeout=120000)
            assert requests[0] == expected and f"{NIGHTLY}{name}.wasm" in requests
            assert frame.evaluate("document.activeElement !== document.getElementById('canvas')")
            if name == "mne_browse" and sample:
                # The host retains focus until the user tabs from Close workspace through Show address.
                page.keyboard.press("Tab")
                page.keyboard.press("Tab")
                frame.wait_for_function("document.activeElement === document.getElementById('canvas')", timeout=5000)
                with page.expect_file_chooser(timeout=15000) as chooser:
                    run_command(page, "browse.open")
                chooser.value.set_files(sample.resolve())
                path = "/home/web_user/files/" + sample.name
                frame.wait_for_function("path => Module.FS.analyzePath(path).exists", arg=path, timeout=15000)
                digest = frame.evaluate("""async path => {
                    const bytes = Uint8Array.from(Module.FS.readFile(path));
                    return Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)));
                }""", path)
                assert bytes(digest) == hashlib.sha256(sample.read_bytes()).digest()
                page.wait_for_timeout(2500)
                if sample.name == "sample_audvis_trunc_raw.fif":
                    check_event_export(page, frame, screenshots)
            launcher.locator("#workspace iframe").screenshot(path=screenshots / f"{name}-embedded.png")
            launcher.locator("#embed").click()
            assert not launcher.locator("#workspace iframe").count()
        else:
            if mode != "text":
                launcher.locator("#open").click()
                page.wait_for_function("window.links.length === 1", timeout=5000)
                assert page.evaluate("window.links") == [expected]
            if mode in ("text", "denied"):
                launcher.locator("#address").wait_for(timeout=5000)
                assert launcher.locator("#address").input_value() == expected
            assert not requests
            page.locator("#app").screenshot(path=screenshots / f"{name}-{mode}.png")
        page.evaluate("""document.getElementById("app").contentWindow.postMessage(
            {jsonrpc:"2.0", method:"ui/resource-teardown", id:99}, "*")""")
        page.wait_for_function("document.title === 'Closed'", timeout=5000)
        assert not failures, failures
        print(f"{name} ({mode}) passed", flush=True)
    finally:
        if failures:
            print(f"{name} ({mode}) errors: {failures}", flush=True)
        context.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the WebAssembly application pages")
    parser.add_argument("--view", type=Path, default=Path(__file__).resolve().parents[2] / "src/tools/server/mne_mcp/browser.html")
    parser.add_argument("--screenshots", type=Path, required=True)
    parser.add_argument("--open", type=Path, help="sample FIFF recording to select inside MNE Browse")
    parser.add_argument("--executable", help="an installed Chromium or Edge binary")
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    view = args.view.read_text(encoding="utf-8")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.executable, args=["--enable-unsafe-swiftshader"])
        for mode in ("text", "open", "denied"):
            exercise(browser, view, args.folder, args.screenshots, PAGES[0], mode, args.open)
        for name in PAGES:
            exercise(browser, view, args.folder, args.screenshots, name, "isolated", args.open)
        browser.close()


if __name__ == "__main__":
    main()
