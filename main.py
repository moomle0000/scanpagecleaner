"""Thin application entry point; delegates to the GUI or headless CLI."""
import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan Page Cleaner desktop app")
    parser.add_argument("--cli", action="store_true", help="Run the headless PDF cleanup CLI")
    args, remaining = parser.parse_known_args()
    if args.cli:
        from scanner_cleaner.cli import run_cli
        return run_cli(remaining)
    from scanner_cleaner.gui.main import main as launch_gui
    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
