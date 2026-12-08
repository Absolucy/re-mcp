# SPDX-FileCopyrightText: © 2026 Joe T. Sylve, Ph.D. <joe.sylve@gmail.com>
#
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Stdio-to-HTTP proxy for the re-mcp daemon.

Bridges a stdio MCP connection (from Claude Code or any MCP client) to a
persistent streamable HTTP daemon.  Auto-spawns the daemon if it is not
already running.

This module is the default entry point for ``re-mcp`` (no arguments).
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import anyio
import fastmcp
import httpx
from mcp.client.streamable_http import streamable_http_client
from mcp.server.stdio import stdio_server
from mcp.shared.message import SessionMessage
from mcp.types import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    ErrorData,
    JSONRPCError,
    JSONRPCMessage,
    JSONRPCRequest,
    JSONRPCResponse,
    RequestId,
)

from re_mcp import get_version, resolve_log_file
from re_mcp._process import IS_WINDOWS, pid_alive
from re_mcp.daemon import KEEPALIVE_INTERVAL, _state_dir, daemon_alive, read_state, remove_state

if TYPE_CHECKING:
    from re_mcp.backend import Backend

log = logging.getLogger(__name__)

_DAEMON_STARTUP_TIMEOUT = 15.0
_DAEMON_POLL_INTERVAL = 0.1
_DEFAULT_IDLE_TIMEOUT = 300

# Analysis on large binaries can take minutes; the read timeout must
# accommodate long-running tool calls (decompile, wait_for_analysis, etc.).
_HTTP_CONNECT_TIMEOUT = 30.0
_HTTP_READ_TIMEOUT = 300.0


# ---------------------------------------------------------------------------
# Daemon management
# ---------------------------------------------------------------------------


def _lock_path(state_dir_name: str = "re-mcp") -> str:
    """Return the path of the daemon spawn lock file."""
    return str(_state_dir(state_dir_name) / "daemon.lock")


@contextlib.contextmanager
def _spawn_lock(state_dir_name: str = "re-mcp"):
    """Exclusive lock to prevent concurrent daemon spawns."""
    path = _lock_path(state_dir_name)
    _state_dir(state_dir_name).mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fp:
        if IS_WINDOWS:
            import msvcrt  # noqa: PLC0415

            msvcrt.locking(fp.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    msvcrt.locking(fp.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(fp, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fp, fcntl.LOCK_UN)


def _version_ok(state: dict) -> bool:
    """Return True if the daemon's version matches the current package."""
    current = get_version()
    daemon_ver = state.get("version")
    if not daemon_ver or daemon_ver == "unknown" or current == "unknown":
        return True
    return current == daemon_ver


def _wait_for_exit(pid: int, timeout: float) -> bool:
    """Poll until *pid* exits or *timeout* elapses.  Returns True if exited."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.1)
    return False


def _stop_daemon(state: dict) -> None:
    """Send SIGTERM to the daemon, escalating to SIGKILL if needed."""
    import signal  # noqa: PLC0415

    pid = state["pid"]
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    if _wait_for_exit(pid, 5.0):
        return
    # On Windows os.kill(SIGTERM) already calls TerminateProcess (immediate),
    # so reaching here means the process is truly stuck — nothing more to try.
    if IS_WINDOWS:
        log.error("Daemon pid=%d did not exit after TerminateProcess", pid)
        return
    log.warning("Daemon pid=%d did not exit after SIGTERM, sending SIGKILL", pid)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return
    if not _wait_for_exit(pid, 2.0):
        log.error("Daemon pid=%d did not exit after SIGKILL", pid)


def _ensure_daemon(backend: type[Backend]) -> dict:
    """Return a valid daemon state, spawning a new daemon if needed."""
    state_dir_name = backend.info().state_dir_name
    state = read_state(state_dir_name)
    if state is not None and daemon_alive(state) and _version_ok(state):
        log.debug("Reusing existing daemon (pid=%d, port=%d)", state["pid"], state["port"])
        return state

    with _spawn_lock(state_dir_name):
        state = read_state(state_dir_name)
        if state is not None and daemon_alive(state) and _version_ok(state):
            log.debug("Reusing existing daemon (pid=%d, port=%d)", state["pid"], state["port"])
            return state

        if state is not None and daemon_alive(state):
            log.info(
                "Daemon version mismatch (running=%s, current=%s), restarting",
                state.get("version"),
                get_version(),
            )
            _stop_daemon(state)
            remove_state(state_dir_name)
        elif state is not None:
            log.info("Stale daemon state (pid=%d), spawning new daemon", state["pid"])
            remove_state(state_dir_name)

        return _spawn_daemon(backend)


def _spawn_daemon(backend: type[Backend]) -> dict:
    """Start a daemon subprocess and wait for its state file to appear."""
    info = backend.info()
    state_dir_name = info.state_dir_name
    env_prefix = info.env_prefix
    idle_timeout_env = f"{env_prefix}IDLE_TIMEOUT"
    idle_timeout_str = os.environ.get(idle_timeout_env) or os.environ.get(
        "IDA_MCP_IDLE_TIMEOUT", str(_DEFAULT_IDLE_TIMEOUT)
    )
    try:
        idle_timeout = int(idle_timeout_str)
    except ValueError:
        log.error("%s must be an integer, got %r", idle_timeout_env, idle_timeout_str)
        sys.exit(1)
    if idle_timeout < 0:
        log.error("%s must be >= 0, got %d", idle_timeout_env, idle_timeout)
        sys.exit(1)
    cmd = [
        sys.executable,
        "-m",
        "re_mcp.supervisor",
        "--backend",
        info.name,
        "serve",
        "--idle-timeout",
        str(idle_timeout),
    ]
    log.info("Spawning daemon: %s", " ".join(cmd))

    stderr_dest: int = subprocess.DEVNULL
    stderr_path = resolve_log_file("daemon-spawn", suffix=".stderr")

    with contextlib.ExitStack() as stderr_cleanup:
        if stderr_path:
            stderr_file = stderr_cleanup.enter_context(open(stderr_path, "w"))
            stderr_dest = stderr_file.fileno()

        kwargs: dict = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": stderr_dest,
        }
        if IS_WINDOWS:
            kwargs["creationflags"] = (
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **kwargs)

    deadline = time.monotonic() + _DAEMON_STARTUP_TIMEOUT
    shim_exit_code: int | None = None
    while time.monotonic() < deadline:
        time.sleep(_DAEMON_POLL_INTERVAL)

        state = read_state(state_dir_name)
        if state is not None and daemon_alive(state):
            log.info("Daemon started (pid=%d, port=%d)", state["pid"], state["port"])
            return state

        rc = proc.poll()
        if rc is not None:
            # On Windows the spawned process may be a launcher/shim that exits
            # immediately while the real Python interpreter continues as a
            # grandchild.  Keep polling for the state file instead of failing.
            if IS_WINDOWS:
                if shim_exit_code is None:
                    shim_exit_code = rc
                    log.debug(
                        "Launcher/shim exited with code %d; waiting for daemon state file", rc
                    )
                continue
            msg = f"Daemon process exited immediately with code {rc}"
            if stderr_path:
                msg += f"; see {stderr_path}"
            log.error(msg)
            raise RuntimeError(msg)

    msg = f"Daemon failed to start within {_DAEMON_STARTUP_TIMEOUT:.0f} seconds"
    if shim_exit_code is not None:
        msg += f" (launcher exited with code {shim_exit_code})"
    if stderr_path:
        msg += f"; see {stderr_path}"
    log.error(msg)
    raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Message bridge
# ---------------------------------------------------------------------------


async def _forward(
    reader: anyio.abc.ObjectReceiveStream,
    writer: anyio.abc.ObjectSendStream,
    label: str,
) -> None:
    """Forward messages from *reader* to *writer*, aborting on transport errors."""
    try:
        async for item in reader:
            if isinstance(item, Exception):
                log.error("Transport error (%s): %s", label, item)
                raise item
            await writer.send(item)
        log.debug("Stream ended cleanly (%s)", label)
    except (anyio.ClosedResourceError, anyio.EndOfStream) as exc:
        log.debug("Stream closed (%s): %s", label, type(exc).__name__)
    except Exception:
        log.exception("Unexpected error forwarding (%s)", label)
        raise
    finally:
        await writer.aclose()


def _error_reply(request_id: RequestId, code: int, message: str) -> SessionMessage:
    error = ErrorData(code=code, message=message, data="")
    return SessionMessage(JSONRPCMessage(JSONRPCError(jsonrpc="2.0", id=request_id, error=error)))


async def _client_messages(
    reader: anyio.abc.ObjectReceiveStream,
    stdio_write: anyio.abc.ObjectSendStream,
    pending: set[RequestId],
):
    """Yield client messages for the daemon, recording request ids in *pending*.

    Pre-``initialize`` traffic is handled locally: the daemon rejects any
    sessionless POST other than ``initialize`` with HTTP 400, which would kill
    the bridge. Newer clients (Antigravity) probe with ``server/discover`` first
    and fall back to ``initialize`` on an error, so reply the way direct stdio
    mode does and drop early notifications.
    """
    initialized = False
    async for item in reader:
        if isinstance(item, Exception):
            yield item
            continue
        root = item.message.root
        is_request = isinstance(root, JSONRPCRequest)
        if not initialized and not is_request:
            log.debug("Dropping pre-initialize message: %s", getattr(root, "method", root))
            continue
        if not initialized and root.method != "initialize":
            log.debug("Rejecting pre-initialize request: %s", root.method)
            await stdio_write.send(
                _error_reply(root.id, INVALID_PARAMS, "Invalid request parameters")
            )
            continue
        initialized = True
        if is_request:
            pending.add(root.id)
        yield item


async def _server_messages(reader: anyio.abc.ObjectReceiveStream, pending: set[RequestId]):
    """Yield daemon messages, clearing answered request ids from *pending*."""
    async for item in reader:
        if not isinstance(item, Exception) and isinstance(
            item.message.root, JSONRPCResponse | JSONRPCError
        ):
            pending.discard(item.message.root.id)
        yield item


async def _answer_after_disconnect(
    stdio_read: anyio.abc.ObjectReceiveStream,
    stdio_write: anyio.abc.ObjectSendStream,
    pending: set[RequestId],
) -> None:
    """Fail every unanswered and future request until the client hangs up.

    The proxy can't exit early: stdin is read on a thread that cancellation
    can't interrupt, so the client would otherwise wait on replies that never
    come.
    """
    message = "re-mcp proxy lost its connection to the daemon; restart this MCP server"
    if pending:
        log.error("Daemon connection lost with %d request(s) in flight", len(pending))
    for request_id in pending:
        await stdio_write.send(_error_reply(request_id, INTERNAL_ERROR, message))
    pending.clear()
    async for item in stdio_read:
        if not isinstance(item, Exception) and isinstance(item.message.root, JSONRPCRequest):
            await stdio_write.send(_error_reply(item.message.root.id, INTERNAL_ERROR, message))


async def _keepalive(http_client: httpx.AsyncClient, base_url: str) -> None:
    """Send periodic keepalive pings to prevent daemon idle shutdown."""
    url = f"{base_url}/health"
    while True:
        try:
            resp = await http_client.get(url)
            if resp.status_code != 200:
                log.debug("Keepalive ping returned %d", resp.status_code)
        except httpx.HTTPError:
            log.debug("Keepalive ping failed", exc_info=True)
        await anyio.sleep(KEEPALIVE_INTERVAL)


async def _bridge(state: dict) -> None:
    """Bridge stdio ↔ HTTP, forwarding SessionMessage objects bidirectionally."""
    host = state.get("host", "127.0.0.1")
    base_url = f"http://{host}:{state['port']}"
    url = f"{base_url}{fastmcp.settings.streamable_http_path}"
    headers = {"Authorization": f"Bearer {state['token']}"}

    http_client = httpx.AsyncClient(
        headers=headers,
        timeout=httpx.Timeout(_HTTP_CONNECT_TIMEOUT, read=_HTTP_READ_TIMEOUT),
    )
    pending: set[RequestId] = set()
    async with http_client, stdio_server() as (stdio_read, stdio_write):
        try:
            async with (
                streamable_http_client(url, http_client=http_client) as (
                    http_read,
                    http_write,
                    _,
                ),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(_keepalive, http_client, base_url)
                try:
                    # Inner group scopes the forwarding tasks; when either direction
                    # closes, the inner group exits and the finally cancels the
                    # outer group's keepalive task.
                    async with anyio.create_task_group() as forward_tg:
                        client_messages = _client_messages(stdio_read, stdio_write, pending)
                        server_messages = _server_messages(http_read, pending)
                        forward_tg.start_soon(_forward, client_messages, http_write, "stdio->http")
                        # clone so _forward closing it doesn't stop us replying later
                        forward_tg.start_soon(
                            _forward, server_messages, stdio_write.clone(), "http->stdio"
                        )
                finally:
                    tg.cancel_scope.cancel()
        except Exception:
            # a failed POST (daemon gone, HTTP error, read timeout) raises out of
            # the mcp client and takes the whole bridge down with it
            log.exception("Daemon connection failed")
        async with stdio_write:
            await _answer_after_disconnect(stdio_read, stdio_write, pending)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def stop(backend: type[Backend]) -> bool:
    """Stop the running daemon.  Returns True if a daemon was stopped."""
    state_dir_name = backend.info().state_dir_name
    state = read_state(state_dir_name)
    if state is None or not daemon_alive(state):
        if state is not None:
            remove_state(state_dir_name)
        return False
    _stop_daemon(state)
    remove_state(state_dir_name)
    return True


def main(backend: type[Backend]) -> None:
    """Proxy entry point: ensure daemon is running, then bridge stdio to it."""
    from re_mcp import configure_logging  # noqa: PLC0415

    configure_logging(label="proxy", env_prefix=backend.info().env_prefix)

    state = _ensure_daemon(backend)
    anyio.run(_bridge, state)
