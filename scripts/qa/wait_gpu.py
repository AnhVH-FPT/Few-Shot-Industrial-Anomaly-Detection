"""Wait until no other Python job uses the GPU and at least 5,000 MiB of VRAM are free in three checks, one minute apart.

The PI runs other projects and games on the same machine. Chain it before a GPU job:

    python scripts/qa/wait_gpu.py; if ($?) { python <job> --auto-resume }        # PowerShell
    python scripts/qa/wait_gpu.py && python <job> --auto-resume                  # Bash
"""
import subprocess
import time


def smi(*args: str) -> str:
    return subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout


def main() -> None:
    ok, free = 0, ""
    while ok < 3:
        busy = "python" in smi("--query-compute-apps=process_name").lower()
        free = smi("--query-gpu=memory.free").strip()
        ok = ok + 1 if free.isdigit() and int(free) >= 5000 and not busy else 0
        if ok < 3:
            time.sleep(60)
    print("GPU free:", free, "MiB")


if __name__ == "__main__":
    main()
