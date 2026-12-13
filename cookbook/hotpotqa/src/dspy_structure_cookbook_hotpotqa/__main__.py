"""Inspect or explicitly run the HotpotQA cookbook."""

from dspy_structure_cookbook_hotpotqa.study import main


def cli() -> None:
    """Console scripts return no object to the process exit-code handler."""
    main()


if __name__ == "__main__":
    cli()
