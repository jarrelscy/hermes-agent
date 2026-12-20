"""Serve DeepSeek Harness computer use (``dsh --profile cua-mcp``) to Hermes over SSH.

Runs on the Windows PC in the logged-in user's desktop session (started by a
scheduled task at logon). Programs started over SSH run outside the desktop
session and cannot see or drive it, so the MCP server must be started from here.

Listens on 127.0.0.1 only. Each connection gets its own ``dsh --profile cua-mcp``
process; bytes are copied both ways until either side closes. Hermes connects
with ``ssh -W 127.0.0.1:<port> user@pc`` as an MCP stdio command, so the port is
never open on the network and SSH does the authentication.

Usage:  pythonw dsh_cua_bridge.py [--port 47321] [--consent elicit|allow]
                                  [--node <node.exe> --bin <checkout>/apps/cli/lib/bin.js]

With --bin, a source checkout is run (node <bin> --profile cua-mcp) in place of the
installed dsh command. %USERPROFILE%\.dotnet is put on PATH when present, because a
source checkout builds the Windows helper with the .NET SDK on first start.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import shutil
import sys
from pathlib import Path

LOG = Path(os.environ.get("LOCALAPPDATA", ".")) / "hermes-dsh-bridge" / "bridge.log"


async def _pump(reader: asyncio.StreamReader, writer) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, BrokenPipeError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


def _dsh_command(node: str | None = None, bin_js: str | None = None) -> list[str]:
    if bin_js:
        return [node or shutil.which("node") or "node", bin_js, "--profile", "cua-mcp"]
    exe = shutil.which("dsh") or shutil.which("dsh.cmd") or shutil.which("dsh.exe")
    if not exe:
        raise FileNotFoundError("dsh is not on PATH (DeepSeek Harness: Manage dsh Command... > Install)")
    if exe.lower().endswith((".cmd", ".bat")):
        return ["cmd", "/c", exe, "--profile", "cua-mcp"]
    return [exe, "--profile", "cua-mcp"]


def _child_env(consent: str, node: str | None) -> dict[str, str]:
    env = dict(os.environ, DSH_CUA_CONSENT=consent)
    extra = []
    if node:
        extra.append(str(Path(node).parent))
    dotnet = Path(os.environ.get("USERPROFILE", "")) / ".dotnet"
    if (dotnet / "dotnet.exe").exists():
        extra.append(str(dotnet))
        env.setdefault("DOTNET_ROOT", str(dotnet))
    if extra:
        env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def _keep_stderr(path: Path, pid: int, keep: int = 20) -> None:
    """Keep a dsh process's stderr as dsh-<pid>.err when it wrote any; keep only the newest few."""
    try:
        if path.stat().st_size == 0:
            path.unlink()
            return
        target = path.with_name(f"dsh-{pid}.err")
        path.replace(target)
        logging.info("dsh pid %s stderr kept in %s", pid, target.name)
        old = sorted(path.parent.glob("dsh-*.err"), key=lambda p: p.stat().st_mtime)[:-keep]
        for p in old:
            p.unlink()
    except OSError as exc:
        logging.warning("could not keep dsh stderr %s: %s", path, exc)


async def _handle(client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter, args) -> None:
    peer = client_w.get_extra_info("peername")
    env = _child_env(args.consent, args.node)
    err_path = LOG.parent / f"dsh-{peer[1] if peer else 'x'}.err"
    err = open(err_path, "wb")
    try:
        proc = await asyncio.create_subprocess_exec(
            *_dsh_command(args.node, args.bin), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=err, env=env,
            creationflags=getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        logging.error("could not start dsh for %s: %s", peer, exc)
        err.close()
        client_w.close()
        return
    logging.info("connection %s -> dsh pid %s", peer, proc.pid)
    up = asyncio.create_task(_pump(client_r, proc.stdin))
    down = asyncio.create_task(_pump(proc.stdout, client_w))
    await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
    for t in (up, down):
        t.cancel()
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.kill()
    err.close()
    _keep_stderr(err_path, proc.pid)
    logging.info("connection %s closed (dsh exit %s)", peer, proc.returncode)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=47321)
    ap.add_argument("--consent", choices=["elicit", "allow"], default="elicit")
    ap.add_argument("--node", help="node.exe used with --bin")
    ap.add_argument("--bin", help="apps/cli/lib/bin.js of a built source checkout")
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = await asyncio.start_server(lambda r, w: _handle(r, w, args), "127.0.0.1", args.port)
    logging.info("listening on 127.0.0.1:%s (consent=%s, command=%s)", args.port, args.consent,
                 " ".join(_dsh_command(args.node, args.bin)))
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    asyncio.run(main())
