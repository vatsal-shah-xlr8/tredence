"""Run the same plotting scripts for fresh results and saved measurements."""

from pathlib import Path
import subprocess
import sys


def draw_chart(plot, source, *options):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    subprocess.run(
        [sys.executable, str(scripts / f"plot_{plot}.py"), str(source), *options],
        check=True,
    )
