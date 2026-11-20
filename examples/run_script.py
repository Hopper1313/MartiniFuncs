"""Run another example script with its arguments: python examples/run_script.py SCRIPT [ARGS...].

Lets one cluster array job run tasks of different scripts (one task per line of work)."""
import runpy
import sys

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
