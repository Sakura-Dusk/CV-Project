"""Unified FlowContact visualization entry point.

The task and input mode are intentionally small and explicit::

    python flow_contact_viz.py --task pusht --input rgb
    python flow_contact_viz.py --task pusht --input state
    python flow_contact_viz.py --task pushany

Task-specific options are forwarded to the existing PushT and PushAny
visualizers.  The old script names and their options remain available for
backward compatibility.
"""

from __future__ import annotations

import argparse
import sys


def parse_frontend_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run the FlowContact PushT or PushAny visualization",
        epilog=(
            "PushT RGB mode uses exact start/goal state only to initialize the "
            "physical simulator. All subsequent model and control feedback is "
            "RGB-derived. PushAny accepts exact simulator state only."
        ),
    )
    parser.add_argument("--task", choices=("pusht", "pushany"), default="pusht")
    parser.add_argument(
        "--input",
        choices=("rgb", "state"),
        default=None,
        help="PushT input mode. PushAny only supports state.",
    )
    parser.add_argument(
        "--pose-source",
        choices=("rgb", "state"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_known_args()


def main() -> int:
    frontend, remaining = parse_frontend_args()
    if frontend.input is not None and frontend.pose_source is not None:
        if frontend.input != frontend.pose_source:
            raise SystemExit("--input and --pose-source specify different input modes")
    input_source = frontend.input or frontend.pose_source or "state"
    if frontend.task == "pushany" and input_source == "rgb":
        raise SystemExit("PushAny currently supports only --input state")

    # Keep the task-specific parsers as the source of truth for their full
    # option sets.  The unified options are consumed here and the normalized
    # input mode is passed to the selected parser.
    sys.argv = [sys.argv[0], *remaining, "--input", input_source]
    if frontend.task == "pusht":
        from pusht_flow_contact_viz import main as run_pusht

        result = run_pusht()
    else:
        from pushany_flow_contact_viz import main as run_pushany

        result = run_pushany()
    return int(result) if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
