r"""Module: deploy.check_hosting

Description: Work through "Check after installing" (docs/HOSTING.md) in a headless browser.

The checks run against the real services of ``deploy/``: two people sign in, mesh, save,
download, upload, cancel, run out of memory and close their tabs. CI runs it with two trial
accounts, written by ``--prepare``. With ``--local`` it runs against one app started by hand,
without sign-in or containers, to try the browser part.

Example:
    python deploy/check_hosting.py --prepare
    python deploy/check_hosting.py --url https://localhost/app/voxelmesh
    python deploy/check_hosting.py --url http://127.0.0.1:8080/ --local

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-24
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from itertools import count
from pathlib import Path
from typing import Any

import aiohttp
import yaml

_log = logging.getLogger("check_hosting")

SETTINGS = Path(__file__).parent / "application.yml"
USERS = ("alice@example.com", "bob@example.com")
PASSWORD = "trial-only"
FOLDERS = Path("/srv/voxelmesh/users")
IMAGE = "voxelmesh:latest"
MEMORY_LIMIT = "2g"  # low, so that a large mesh runs out of it
LARGE_UPLOAD = 200 * 10**6  # bytes; above the default limit of most proxies
MEMORY_RISE = 200  # MB a large download may add to the server's peak
_PORT = 9333

# The page sits in a frame under ShinyProxy and at the top without it. ``find`` passes over what is
# disabled: a click there is lost, and buttons stay disabled a moment after "Mesh ready".
_HELPERS = """
window.D = () => document.querySelector('iframe')?.contentDocument ?? document;
window.shown = e => e.getClientRects().length > 0;
window.enabled = e => !e.closest(':disabled, .v-card--disabled, .v-list-item--disabled');
window.find = (selector, text) => [...D().querySelectorAll(selector)].filter(shown).filter(enabled)
  .find(e => e.innerText.trim().toLowerCase() === text.toLowerCase());
window.field = label => [...D().querySelectorAll('label')]
  .filter(e => e.innerText.trim() === label)
  .map(e => D().getElementById(e.htmlFor)).find(e => e && shown(e));
"""


def prepare(path: Path = SETTINGS) -> None:
    """Turn the settings into those of a trial: two accounts with passwords, little memory.

    Raises:
        RuntimeError: Outside CI, because the password is public: a real server with these
            settings would let anyone in.
    """
    if os.environ.get("CI") != "true":
        raise RuntimeError("--prepare writes a public password: only for a throwaway CI runner")
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    proxy = settings["proxy"]
    del proxy["openid"]
    proxy["authentication"] = "simple"
    proxy["users"] = [{"name": name, "password": PASSWORD} for name in USERS]
    spec = proxy["specs"][0]
    spec["access-users"] = list(USERS)
    spec["container-memory-limit"] = MEMORY_LIMIT
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8", newline="\n")


def docker(*args: str) -> str:
    """Output of a ``docker`` command."""
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def containers() -> dict[str, str]:
    """Container of the app by the person whose folder it has."""
    found = {}
    for cid in docker("ps", "-q", "--filter", f"ancestor={IMAGE}").split():
        source = docker("inspect", "-f", "{{range .Mounts}}{{.Source}}{{end}}", cid)
        found[Path(source).name] = cid
    return found


def server_peak(cid: str, reset: bool = False) -> float:
    """Largest memory (MB) a container's web server has held; ``reset`` starts again from now."""
    code = (
        "import pathlib\n"
        "for p in pathlib.Path('/proc').glob('[0-9]*'):\n"
        "    if b'voxelmesh_web' in (p / 'cmdline').read_bytes().split(b'\\0'):\n"
        + ("        (p / 'clear_refs').write_text('5')\n" if reset else "")
        + "        print((p / 'status').read_text().split('VmHWM:')[1].split()[0])\n"
    )
    return int(docker("exec", cid, "/opt/conda/bin/python", "-c", code).split()[0]) / 1000


def memory_kills(cid: str) -> int:
    """Processes of a container the kernel has killed for exceeding its memory limit."""
    events = docker("exec", cid, "cat", "/sys/fs/cgroup/memory.events")
    return int(dict(line.split() for line in events.splitlines())["oom_kill"])


class Browser:
    """Headless Chrome over its debugging protocol."""

    def __init__(self, socket: aiohttp.ClientWebSocketResponse) -> None:
        """Speak through the browser's own websocket."""
        self.socket = socket
        self.ids = count(1)

    async def send(self, method: str, session: str | None = None, **params: Any) -> Any:
        """One command, to the browser or to a tab's ``session``."""
        number = next(self.ids)
        message: dict[str, Any] = {"id": number, "method": method, "params": params}
        if session:
            message["sessionId"] = session
        await self.socket.send_json(message)
        while True:
            answer = await self.socket.receive_json(timeout=600)
            if answer.get("id") == number:
                if "error" in answer:
                    raise RuntimeError(f"{method}: {answer['error']}")
                return answer["result"]

    async def person(self) -> str:
        """A browser context of its own: separate cookies."""
        return str((await self.send("Target.createBrowserContext"))["browserContextId"])

    async def tab(self, context: str, url: str) -> "Tab":
        """Open ``url`` in a new tab of a context."""
        target = await self.send("Target.createTarget", url="about:blank", browserContextId=context)
        attached = await self.send(
            "Target.attachToTarget", targetId=target["targetId"], flatten=True
        )
        tab = Tab(self, target["targetId"], attached["sessionId"])
        await tab.send("Page.enable")
        await tab.send("Page.addScriptToEvaluateOnNewDocument", source=_HELPERS)
        await tab.send(
            "Emulation.setDeviceMetricsOverride",
            width=1400,
            height=950,
            deviceScaleFactor=1,
            mobile=False,
        )
        await tab.send("Page.navigate", url=url)
        return tab


class Tab:
    """One tab of the app."""

    def __init__(self, browser: Browser, target: str, session: str) -> None:
        """Wrap an attached target."""
        self.browser, self.target, self.session = browser, target, session

    async def send(self, method: str, **params: Any) -> Any:
        """One command to this tab."""
        return await self.browser.send(method, self.session, **params)

    async def js(self, expression: str) -> Any:
        """Value of a JavaScript expression; ``None`` while the page is changing."""
        try:
            answer = await self.send(
                "Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True
            )
        except RuntimeError:  # the document it ran in went away
            return None
        return answer["result"].get("value")

    async def wait(self, expression: str, what: str, seconds: float = 90) -> None:
        """Until an expression is true.

        Raises:
            TimeoutError: With what was waited for and the text of the page.
        """
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if await self.js(expression):
                return
            await asyncio.sleep(0.5)
        text = await self.js("window.D && D().body.innerText")
        raise TimeoutError(f"no {what} after {seconds:.0f} s; the page shows: {str(text)[:800]}")

    async def says(self, text: str, seconds: float = 90) -> None:
        """Until the page shows ``text``."""
        await self.wait(
            f"!!window.D && !!D().body && D().body.innerText.includes({json.dumps(text)})",
            repr(text),
            seconds,
        )

    async def click(self, selector: str, text: str) -> None:
        """Click the shown element of ``selector`` that reads ``text``."""
        found = f"find({json.dumps(selector)}, {json.dumps(text)})"
        await self.wait(f"!!window.find && !!{found}", f"{text!r} to click")
        await self.js(f"{found}.click()")
        await asyncio.sleep(1)

    async def type_in(self, label: str, text: str) -> None:
        """Replace the content of the field with this label."""
        found = f"field({json.dumps(label)})"
        await self.wait(f"!!{found}", f"field {label!r}")
        await self.js(f"{found}.focus(); {found}.select()")
        await self.send("Input.insertText", text=text)
        await self.js(
            f"{found}.dispatchEvent(new Event('change', {{bubbles: true}})); {found}.blur()"
        )
        await asyncio.sleep(2)

    async def choose_file(self, path: Path) -> None:
        """Give a file to the upload field."""
        answer = await self.send(
            "Runtime.evaluate", expression="D().querySelector('.vm-upload input[type=file]')"
        )
        await self.send(
            "DOM.setFileInputFiles", files=[str(path)], objectId=answer["result"]["objectId"]
        )

    async def screenshot(self, path: Path) -> None:
        """Save what the tab shows."""
        data = (await self.send("Page.captureScreenshot"))["data"]
        path.write_bytes(base64.b64decode(data))

    async def close(self) -> None:
        """Close the tab, as a person would."""
        await self.browser.send("Target.closeTarget", targetId=self.target)


async def sign_in(tab: Tab, url: str, user: str) -> None:
    """Wait until the tab shows the app, signing in first where asked to."""
    await tab.wait(
        "!!window.D && !!D().body && (!!document.querySelector('input[name=password]') "
        "|| D().body.innerText.includes('Voxel Meshes'))",
        "sign-in form or app",
        180,
    )
    if await tab.js("!!document.querySelector('input[name=password]')"):
        await tab.js(
            f"document.querySelector('input[name=username]').value = {json.dumps(user)};"
            f"document.querySelector('input[name=password]').value = {json.dumps(PASSWORD)};"
            "document.querySelector('input[name=password]').form.submit()"
        )
        await asyncio.sleep(3)
        await tab.send("Page.navigate", url=url)
    await tab.says("Export", 180)  # the toolbar of the app itself
    await asyncio.sleep(3)


async def open_example(tab: Tab, title: str) -> None:
    """Start over and open an example of the start page."""
    await tab.click("button", "Project")
    await tab.click(".v-list-item-title", "New")
    if await tab.js("!!find('button', 'Discard')"):
        await tab.click("button", "Discard")
    await tab.says("Start a mesh")
    await tab.click(".v-card .text-caption", title)
    await tab.wait("!D().body.innerText.includes('Start a mesh')", "model", 180)
    await asyncio.sleep(3)


async def set_size(tab: Tab, millimetres: str) -> None:
    """Set the cell size on the Grid step."""
    await tab.click(".v-list-item-title", "Grid")
    await tab.type_in("Cell size", millimetres)


async def mesh(tab: Tab, cells: int) -> None:
    """Generate the mesh and wait for that many cells."""
    await tab.click("button", "Generate mesh")
    await tab.says(f"Mesh ready: {cells:,} cells", 300)


async def download(tab: Tab) -> int:
    """Bytes of the CGNS download, read as a stream from the link of the Export step."""
    await tab.click(".v-list-item-title", "Export")
    await tab.wait("!!find('a.v-btn', 'Download mesh')", "download link")
    return int(
        await tab.js(
            "(async () => { const answer = await D().defaultView.fetch("
            "find('a.v-btn', 'Download mesh').href); if (!answer.ok) return -answer.status;"
            "const reader = answer.body.getReader(); let size = 0;"
            "for (;;) { const part = await reader.read(); if (part.done) return size;"
            "size += part.value.length; } })()"
        )
    )


async def check(url: str, local: bool, shots: Path) -> list[str]:
    """Run every check.

    Args:
        url: Address of the app.
        local: One app without sign-in or containers.
        shots: Folder for a screenshot of each failure.

    Returns:
        The names of the checks that failed.
    """
    failed: list[str] = []
    shots.mkdir(parents=True, exist_ok=True)
    profile = tempfile.mkdtemp(prefix="check-chrome-")
    command = [
        _chrome(),
        "--headless=new",
        f"--remote-debugging-port={_PORT}",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-sandbox",
        "--ignore-certificate-errors",  # Caddy's own certificate for localhost
        "--enable-unsafe-swiftshader",
        "--disable-background-timer-throttling",
        "--disable-renderer-backgrounding",
        "about:blank",
    ]
    chrome = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        async with aiohttp.ClientSession() as http:
            address = await _debugger(http)
            async with http.ws_connect(address, max_msg_size=0) as socket:
                await _checks(Browser(socket), url, local, shots, failed)
    finally:
        chrome.terminate()
        chrome.wait()
    return failed


def _chrome() -> str:
    for path in (
        "/usr/bin/google-chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        if Path(path).is_file():
            return path
    raise FileNotFoundError("Google Chrome is not installed")


async def _debugger(http: aiohttp.ClientSession) -> str:
    for _ in range(60):
        try:
            async with http.get(f"http://127.0.0.1:{_PORT}/json/version") as answer:
                return str((await answer.json())["webSocketDebuggerUrl"])
        except aiohttp.ClientError:
            await asyncio.sleep(0.5)
    raise TimeoutError("Chrome did not start")


async def _checks(browser: Browser, url: str, local: bool, shots: Path, failed: list[str]) -> None:
    alice, bob = await browser.person(), await browser.person()
    tab = await browser.tab(alice, url)

    async def step(name: str, run: Callable[[], Awaitable[None]]) -> None:
        began = time.monotonic()
        try:
            await run()
        except (
            AssertionError,
            KeyError,
            TimeoutError,
            RuntimeError,
            subprocess.CalledProcessError,
        ) as exc:
            _log.error("FAIL %s: %s", name, exc)
            failed.append(name)
            await tab.screenshot(shots / f"{len(failed)}.png")
        else:
            _log.info("ok   %s (%.0f s)", name, time.monotonic() - began)

    async def mesh_and_download() -> None:
        await open_example(tab, "Cube")
        await set_size(tab, "5")
        await mesh(tab, 8_000)
        size = await download(tab)
        assert size > 100_000, f"download gave {size}"

    async def save() -> None:
        await tab.click("button", "Project")
        await tab.click(".v-list-item-title", "Save as...")
        await tab.type_in("Project name", "mine")
        await tab.click("button", "Save")
        await tab.says("Saved project mine")

    async def separate() -> None:
        other = await browser.tab(bob, url)
        await sign_in(other, url, USERS[1])
        await other.says("Start a mesh")
        await other.click("button", "Open a project")
        await other.says("No saved projects yet.")
        running = containers()
        assert set(running) == set(USERS), f"containers of {sorted(running)}"
        assert (FOLDERS / USERS[0] / "mine" / "project.yaml").is_file(), "project not in the folder"
        assert not any((FOLDERS / USERS[1]).iterdir()), "the other folder is not empty"
        await other.close()

    async def large_download() -> None:
        await open_example(tab, "Two-layer slab")
        await set_size(tab, "0.25")
        await mesh(tab, 12_800_000)
        before = 0.0 if local else server_peak(containers()[USERS[0]], reset=True)
        size = await download(tab)
        assert size > 500_000_000, f"download gave {size}"
        if not local:
            rise = server_peak(containers()[USERS[0]]) - before
            _log.info("     %d MB downloaded; the server's peak rose by %.0f MB", size / 1e6, rise)
            assert rise < MEMORY_RISE, f"the server's memory rose by {rise:.0f} MB"

    async def cancel() -> None:
        await open_example(tab, "Cube")  # one material: slow to mesh, yet within the limit
        await set_size(tab, "0.25")  # 64 million cells
        await tab.click("button", "Generate mesh")
        await tab.click("button", "Cancel")
        await tab.says("Meshing cancelled", 30)

    async def out_of_memory() -> None:
        await open_example(tab, "Two-layer slab")
        await set_size(tab, "0.115")  # 132 million cells of two materials
        assert not await tab.js("D().body.innerText.includes('stopped unexpectedly')")
        cid = containers()[USERS[0]]
        before = memory_kills(cid)
        await tab.click("button", "Generate mesh")
        await tab.says("stopped unexpectedly", 600)
        assert memory_kills(cid) > before, "it stopped, but not for its memory limit"
        await set_size(tab, "5")
        await mesh(tab, 2_000)  # the page still works

    async def large_upload() -> None:
        name = "large.stl"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / name
            with path.open("wb") as stream:
                stream.truncate(LARGE_UPLOAD)  # not a model: only the way there is tried
            await open_example(tab, "Cube")
            await tab.choose_file(path)
            # The app answers this once the whole file is there.
            await tab.says(f"Could not load {name}", 300)
        if not local:
            listed = docker(
                "exec", containers()[USERS[0]], "sh", "-c", f"wc -c /tmp/voxelmesh-*/{name}"
            )
            assert int(listed.split()[0]) == LARGE_UPLOAD, f"arrived as {listed}"

    async def idle_stop() -> None:
        await tab.close()
        end = time.monotonic() + 300
        while USERS[0] in containers():
            assert time.monotonic() < end, "the container still runs five minutes later"
            await asyncio.sleep(10)

    async def reopen() -> None:
        nonlocal tab
        tab = await browser.tab(alice, url)
        await sign_in(tab, url, USERS[0])
        await tab.click("button", "Open a project")
        await tab.click(".v-list-item-title", "mine")
        await tab.says("Mesh ready: 8,000 cells", 180)  # a meshed project is meshed again
        assert await tab.js("D().body.innerText.includes('mine')"), "not under its name"

    await step("sign in and open the app", lambda: sign_in(tab, url, USERS[0]))
    if failed:
        return
    await step("mesh and download", mesh_and_download)
    await step("save a project", save)
    if not local:
        await step("two people see only their own files", separate)
    await step("a download above 500 MB, without the server holding it", large_download)
    await step("Cancel stops a long mesh", cancel)
    if not local:
        await step("running out of memory is said and survived", out_of_memory)
    await step("a large upload arrives", large_upload)
    if not local:
        await step("the container stops after its tab is closed", idle_stop)
        await step("a saved project is there on return", reopen)


def main() -> int:
    """Command line; returns 1 if a check failed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument("--prepare", action="store_true", help="write the trial settings and stop")
    parser.add_argument("--url", default="https://localhost/app/voxelmesh")
    parser.add_argument("--local", action="store_true", help="one app, no sign-in or containers")
    parser.add_argument("--shots", type=Path, default=Path("check-shots"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if args.prepare:
        prepare()
        return 0
    failed = asyncio.run(check(args.url, args.local, args.shots))
    _log.info("%s", f"{len(failed)} failed: {', '.join(failed)}" if failed else "all passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
