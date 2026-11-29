"""Run the independently installable sst2 recipe through Pydantic's CLI."""

from pydantic_settings import CliApp

from dspy_structure_cookbook_sst2.settings import Settings


def main():
    """Parse this recipe's typed settings; inspection and help stay offline."""
    CliApp.run(Settings)


if __name__ == "__main__":
    main()
