"""Run a Linux benchmark and sample simultaneous RSS across its process tree."""
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil


def main():
    destination = Path(sys.argv[1])
    command = sys.argv[2:]
    started = time.monotonic()
    peak = 0
    with subprocess.Popen(command) as child:
        root = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                processes = [root, *root.children(recursive=True)]
            except psutil.NoSuchProcess:
                break
            rss = 0
            for process in processes:
                try:
                    rss += process.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, rss)
            time.sleep(0.25)
        code = child.wait()
    result = dict(command=command, returncode=code, wall_seconds=time.monotonic()-started,
                  sampled_tree_rss_bytes=peak, sample_interval_seconds=0.25)
    destination.write_text(json.dumps(result, indent=2) + "\n")
    sys.exit(code)


if __name__ == "__main__":
    main()
