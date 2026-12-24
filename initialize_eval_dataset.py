"""Create or reuse the LangSmith dataset and upload the bundled examples."""

from __future__ import annotations

import json
import os
from pathlib import Path

from langsmith import Client
from dotenv import load_dotenv


def main() -> None:
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"))
    api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    name = os.getenv("LANGSMITH_DATASET", "").strip()
    missing = [
        variable
        for variable, value in (
            ("LANGSMITH_API_KEY", api_key),
            ("LANGSMITH_DATASET", name),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(
            "Missing required environment variable(s): " + ", ".join(missing)
            + ". Set them in the project .env file or your shell environment."
        )
    source = Path(__file__).with_name("sample_eval_dataset.json")
    examples = json.loads(source.read_text(encoding="utf-8"))
    client = Client(api_key=api_key)
    existing = next(iter(client.list_datasets(dataset_name=name)), None)
    if existing is not None:
        print(f"Dataset already exists: {existing.name} ({existing.id}). No examples were added.")
        return
    dataset = client.create_dataset(dataset_name=name, description="Bundled finance advisor evaluation examples")
    for example in examples:
        client.create_example(
            inputs=example["inputs"],
            outputs=example.get("outputs"),
            dataset_id=dataset.id,
        )
    print(f"Created dataset {dataset.name} with {len(examples)} examples.")


if __name__ == "__main__":
    main()
