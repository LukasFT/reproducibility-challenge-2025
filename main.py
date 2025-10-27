"""
Usage:
> python -m main --help

"""

# noqa: ANN201
from pathlib import Path

import pandas as pd
import typer

from reproducibility_challenge.data import load_data
from reproducibility_challenge.train import train_adapters_model, train_full_model

app = typer.Typer()


@app.command()
def table2(
    tasks: list[str] = typer.Option(["mnli", "sst2"], help="Tasks to run."),
    methods: list[str] = typer.Option(["full", "adapters", "prefix", "lora", "mam"], help="Methods to run."),
    n_repeats: int = typer.Option(5, help="Number of repeats per task/method."),
    base_output_dir: Path = typer.Option("./data/results", help="Base output directory."),
) -> None:
    seeds = [42 + i for i in range(n_repeats)]  # Different seed per repeat
    results = []
    for task in tasks:
        print(f"=== Task: {task} ===")

        data, data_meta = load_data(task)

        print("Num train samples:", len(data["train"]))
        print("Num validation samples:", len(data["validation"]))

        for method in methods:
            print(f"--- Method: {method} ---")
            for repnum, seed in enumerate(seeds, start=1):
                model_id = f"{task}-{method}-rep{repnum}"
                output_dir = Path(base_output_dir) / model_id
                print(f"Repeat {repnum}/{n_repeats}")
                print(f"Output dir: {output_dir}")

                if method == "full":
                    model, model_meta = train_full_model(
                        dataset=data,
                        dataset_meta=data_meta,
                        output_dir=output_dir,
                        seed=seed,
                    )
                else:
                    model, model_meta = train_adapters_model(
                        method,
                        model_id=model_id,
                        dataset=data,
                        dataset_meta=data_meta,
                        output_dir=output_dir,
                        seed=seed,
                    )

                results.append({"task": task, "method": method, "repnum": repnum, **model_meta["metrics"]})

    print("=== Summary ===")
    results = pd.DataFrame(results)
    results.to_csv(base_output_dir / "results_table2.csv", index=False)
    print(results)


if __name__ == "__main__":
    app()
