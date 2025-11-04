"""
Usage:
> python -m main --help

"""

# noqa: ANN201
import datetime
from pathlib import Path

import adapters
import pandas as pd
import torch
import typer

from reproducibility_challenge.data import load_data
from reproducibility_challenge.train import train_adapters_model, train_full_model

app = typer.Typer()


def _get_adapter_config(adapter_name: str) -> adapters.AdapterConfig:
    """Add an adapter to the model based on the specified method and arguments."""
    if adapter_name == "adapters":
        return adapters.DoubleSeqBnConfig()
    if adapter_name == "prefix":
        return adapters.PrefixTuningConfig()
    if adapter_name == "lora":
        return adapters.LoRAConfig(r=16)
    if adapter_name == "mam":
        return adapters.MAMConfig()
    raise ValueError(f"Invalid adapter method: {adapter_name}")


@app.command()
def table2(
    tasks: list[str] = typer.Option(["mnli", "sst2"], help="Tasks to run."),
    methods: list[str] = typer.Option(["adapters", "prefix", "lora", "mam", "full"], help="Methods to run."),
    n_repeats: int = typer.Option(5, help="Number of repeats per task/method."),
    base_output_dir: Path = typer.Option("./data/results", help="Base output directory."),
    start_seed: int = typer.Option(42, help="Starting random seed."),
) -> None:
    start_time = datetime.datetime.now()
    seeds = [start_seed + i for i in range(n_repeats)]  # Different seed per repeat
    results = []

    print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    for task in tasks:
        print(f"=== Task: {task} ===")

        data, data_meta = load_data(task)

        print("Num train samples:", len(data["train"]))
        print("Num validation samples:", len(data["validation"]))

        for method in methods:
            print(f"--- Method: {method} ---")
            for repnum, seed in enumerate(seeds, start=1):
                model_id = f"{task}-{method}-rep{seed}"
                output_dir = Path(base_output_dir) / model_id
                print(f"Repeat {repnum}/{n_repeats}")
                print(f"Output dir: {output_dir}")

                if method == "full":
                    model, model_metrics = train_full_model(
                        dataset=data,
                        dataset_meta=data_meta,
                        output_dir=output_dir,
                        seed=seed,
                    )
                else:
                    model, model_metrics = train_adapters_model(
                        adapter_config=_get_adapter_config(method),
                        model_head_id=model_id,
                        dataset=data,
                        dataset_meta=data_meta,
                        output_dir=output_dir,
                        seed=seed,
                    )

                results.append(
                    {
                        "task": task,
                        "method": method,
                        "repnum": repnum,
                        "seed": seed,
                        "model_id": model_id,
                        **model_metrics,
                    }
                )

                print("=== Summary so far ===")
                _summarize_results(base_output_dir, start_time, results)

    print("=== Summary ===")
    _summarize_results(base_output_dir, start_time, results)


def _summarize_results(base_output_dir: Path, start_time: datetime.datetime, results: list[dict]) -> pd.DataFrame:
    results_df = pd.DataFrame(results)
    save_to = base_output_dir / f"results_table2-{start_time.strftime('%Y%m%d-%H%M%S')}.csv"
    if not base_output_dir.exists():
        base_output_dir.mkdir(parents=True, exist_ok=True)
    if save_to.exists():
        save_to.unlink()
    results_df.to_csv(save_to, index=False)
    print(f"Results saved to: {save_to}")
    print(results_df)
    return results_df


if __name__ == "__main__":
    app()
