"""Launch the RF collector. Run with --help for command-line options."""

from rfcollector.cli import main


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        traceback.print_exc()
        raise SystemExit(1)
