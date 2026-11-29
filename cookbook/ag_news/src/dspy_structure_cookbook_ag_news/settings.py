"""Typed CLI/application settings owned by the ag_news recipe."""

from dspy_structure_cookbook.settings import RecipeSettings


class Settings(RecipeSettings):
    """Inspect ag_news offline, or opt into an explicitly configured task endpoint."""

    def cli_cmd(self):
        """Build an isolated portfolio and use shared native execution mechanics."""
        from dspy_structure_cookbook.run import execute_recipe
        from dspy_structure_cookbook_ag_news.recipe import build

        execute_recipe(self, build())
