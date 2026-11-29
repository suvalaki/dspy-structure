"""Third lesson: native Choice evidence with a separate, mocked decision LM.

Only the final provider HTTP boundary is mocked. Uniform probabilities exercise
context and sampling mechanics, not a language model's selection quality.
"""

import json

from examples.nested import run_example


def main() -> None:
    """Run bounded offline semantic sampling without reading credentials."""
    print(json.dumps(run_example("semantic-mock", budget=4), indent=2))


if __name__ == "__main__":
    main()
