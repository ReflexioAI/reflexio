from pydantic import BaseModel, ConfigDict


class Prompt(BaseModel):
    """Self-contained prompt loaded from a .prompt.md file with YAML frontmatter."""

    model_config = ConfigDict(frozen=True)

    active: bool = False
    description: str | None = None
    changelog: str | None = None
    variables: tuple[str, ...]
    content: str
