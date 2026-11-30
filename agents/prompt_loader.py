"""Load system prompts from scenario-owned text files."""

from pathlib import Path


class PromptLoader:
    """Read prompt files without normalizing or rewriting their contents."""

    def __init__(self, base_dir: str | Path) -> None:
        self._base_dir = Path(base_dir).resolve()

    def load(self, prompt_file: str | Path) -> str:
        relative_path = Path(prompt_file)
        if relative_path.is_absolute():
            raise ValueError("prompt_file must be relative to the scenario directory")

        path = (self._base_dir / relative_path).resolve()
        if self._base_dir not in path.parents:
            raise ValueError("prompt_file must stay within the scenario directory")
        if not path.is_file():
            raise FileNotFoundError(f"system prompt file does not exist: {path}")

        with path.open("r", encoding="utf-8", newline="") as file:
            prompt = file.read()
        if not prompt.lstrip("\ufeff").strip():
            raise ValueError(f"system prompt file is empty: {path}")
        return prompt
