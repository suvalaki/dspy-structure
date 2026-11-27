"""Run the gsm8k project with the shared native cookbook runner."""

from dspy_structure_cookbook.run import main as run


def main():
    """Run this project's task unless an explicit --tasks argument is supplied."""
    run(default_tasks=("gsm8k",))


if __name__ == "__main__":
    main()
