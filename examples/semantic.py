"""Third lesson: native Choice evidence with a separate, mocked decision LM.

Only the native System One HTTP boundary is mocked; chat requests are refused.
Uniform probabilities exercise complete-architecture context and decision-only
completion exclusion, not a decision model's selection quality. The task modules in this lesson are deterministic
Python, so they require no task-model client.
"""

import json

from examples.nested import run_example


def main() -> None:
    """Run bounded offline semantic sampling without reading credentials."""
    print(json.dumps(run_example("semantic-mock", budget=4), indent=2))


if __name__ == "__main__":
    main()
