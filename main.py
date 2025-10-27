"""
Usage:
> python -m main --help

"""

# noqa: ANN201
from pathlib import Path

import typer

from reproducibility_challenge.data import load_data
from reproducibility_challenge.train import train_model

app = typer.Typer()


@app.command()
def table2(
    tasks: list[str] = typer.Option(["mnli", "sst2"], help="Tasks to run."),
    model_name: str = typer.Option("roberta-base", help="Model name."),
    methods: list[str] = typer.Option(["full", "adapters", "prefix", "lora", "mam"], help="Methods to run."),
    n_repeats: int = typer.Option(5, help="Number of repeats per task/method."),
    base_output_dir: Path = typer.Option("./data/results", help="Base output directory."),
) -> None:
    print(f"Model: {model_name}")
    for task in tasks:
        print(f"=== Task: {task} ===")

        data, data_meta = load_data(task, model_name=model_name)

        print("Num train samples:", len(data["train"]))
        print("Num validation samples:", len(data["validation"]))

        for method in methods:
            print(f"--- Method: {method} ---")
            for repnum in range(1, n_repeats + 1):
                output_dir = Path(base_output_dir) / f"{task}-{method}-rep{repnum}"
                print(f"Repeat {repnum}/{n_repeats}")
                print(f"Output dir: {output_dir}")
                model, model_meta = train_model(method, data, data_meta, output_dir=output_dir)


if __name__ == "__main__":
    app()
