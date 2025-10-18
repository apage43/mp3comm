from hashlib import sha256
from pathlib import Path

import typer
from rich.console import Console
from typing_extensions import Annotated

from .frames import iter_mp3_frames

console = Console(stderr=True)


def comm(
    inputs: list[Path],
    output: Path,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
):
    if output.exists():
        console.print(f'refusing to overwrite existing file {output}')
    framesets = []
    flens = []
    for ipath in inputs:
        with open(ipath, "rb") as h:
            frameset = set()
            flen = 0
            for frame in iter_mp3_frames(h):
                flen = flen + 1
                digest = sha256(frame.frame_bytes).digest()
                frameset.add(digest)
            framesets.append(frameset)
            flens.append(flen)
    comm = set.intersection(*framesets)
    if verbose:
        for ipath, flen, frameset in zip(inputs, flens, framesets):
            console.print(
                f"{ipath} - {flen} frames, {len(frameset)} unique in file, {len(frameset - comm)} uncommon"
            )

    with open(inputs[0], "rb") as h, open(output, "wb") as o:
        for frame in iter_mp3_frames(h):
            digest = sha256(frame.frame_bytes).digest()
            if digest in comm:
                o.write(frame.frame_bytes)
    if verbose:
        console.print(f"{len(comm)} common frames written to {output}")


def run():
    typer.run(comm)
