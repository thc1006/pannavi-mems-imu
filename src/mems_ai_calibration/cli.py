import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="mems-ai-calibration CLI")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in demo (equivalent to: make demo)",
    )
    args = parser.parse_args()

    if args.demo:
        import subprocess
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        subprocess.check_call(["make", "demo"], cwd=str(root))
    else:
        parser.print_help()
