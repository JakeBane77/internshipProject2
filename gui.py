"""Launch the translation benchmark desktop application."""

import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Desktop file browser, workflow launcher, terminal, and output viewer.")
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent,
                        help="Initial file browser and command working directory")
    args = parser.parse_args(argv)
    if not args.workspace.is_dir():
        parser.error(f"Workspace is not a directory: {args.workspace}")
    from src.desktop_gui import BenchmarkApp
    app = BenchmarkApp(args.workspace.resolve())
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
