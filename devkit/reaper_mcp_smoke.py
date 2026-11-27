"""Smoke-test a VST3 in REAPER through the reaper-mcp-server MCP (pip install reaper-mcp-server).

Prerequisites: REAPER 7 is running and python-reapy is configured once
(`python -c "import reapy; reapy.configure_reaper()"` with REAPER open, then restart REAPER).

Usage:
    python devkit/reaper_mcp_smoke.py --plugin "VST3: Calmwave" [--audio some.wav] [--track Voice]

It creates a track, optionally imports audio, adds the plugin and prints its parameters.
Remember: REAPER's parameter readback lags by ~2 s after a change.
"""
import argparse
import asyncio
import json
import os
import shutil

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def server_command() -> str:
    exe = shutil.which("reaper-mcp-server")
    if exe:
        return exe
    return os.path.expandvars(r"%APPDATA%\Python\Python312\Scripts\reaper-mcp-server.exe")


async def call(session: ClientSession, name: str, args: dict) -> str:
    res = await session.call_tool(name, args)
    text = " ".join(c.text for c in res.content if hasattr(c, "text"))
    print(f"## {name} {json.dumps(args, ensure_ascii=False)[:100]}\n{text[:600]}\n")
    return text


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", required=True, help='FX name as REAPER lists it, e.g. "VST3: Calmwave"')
    ap.add_argument("--audio", help="optional audio file to import onto the track")
    ap.add_argument("--track", default="Test")
    a = ap.parse_args()

    async with stdio_client(StdioServerParameters(command=server_command(), args=[])) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            made = json.loads(await call(s, "create_track", {"name": a.track}))
            idx = made["track_index"]
            if a.audio:
                await call(s, "import_audio_file", {"track_index": idx, "file_path": a.audio})
            added = json.loads(await call(s, "add_fx", {"track_index": idx, "fx_name": a.plugin}))
            await call(s, "get_fx_parameters", {"track_index": idx, "fx_index": added["fx_index"]})


asyncio.run(main())
