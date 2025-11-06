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
    """Budget-match all methods to ~0.47% (~590k params) on RoBERTa-base (124.6M)."""
    d = 768      # hidden size for roberta-base
    L = 12       # number of layers

    if adapter_name == "adapters":  # Houlsby (sequential, attn+ffn)
        # r ≈ 16  -> ~589,824 params total (4*L*d*r)
        return adapters.DoubleSeqBnConfig(
            reduction_factor=d / 16,   # r = d / reduction_factor
            init_weights="houlsby",
        )

    if adapter_name == "prefix":  # Prefix Tuning (budget-matched)
        # flat=True removes the heavy MLP reparam that caused your ~8% count
        # P=30 -> ~552,960 params (~0.44%); use 32 if you want ~0.49%
        return adapters.PrefixTuningConfig(
            prefix_length=32,
            flat=True,
        )

    if adapter_name == "lora":  # LoRA (your baseline already ~0.47%)
        return adapters.LoRAConfig(
            r=16,
            alpha=32,
            dropout=0.1,
            init_weights="lora",
        )

    if adapter_name == "mam":  # MAM = Prefix(30, flat) + Parallel FFN Adapter (r=2, s=4)
        return adapters.MAMConfig(
            prefix_tuning=adapters.PrefixTuningConfig(
                prefix_length=30,
                flat=True,
            ),
            adapter=adapters.ParBnConfig(
                reduction_factor=d / 2,   # r_ffn = 2
                is_parallel=True,
                scaling=4.0,              # Scaled PA
                init_weights="mam_adapter",
            ),
        )

    raise ValueError(f"Invalid adapter method: {adapter_name}")


@app.command()
def table2(
    tasks: list[str] = typer.Option(["mnli", "sst2"], help="Tasks to run."),
    methods: list[str] = typer.Option([
        "adapters", 
        "prefix", 
        "lora", 
        "mam", 
        # "full",
    ], help="Methods to run."),
    n_repeats: int = typer.Option(5, help="Number of repeats per task/method."),
    base_output_dir: Path = typer.Option("./data/results", help="Base output directory."),
    start_seed: int = typer.Option(42, help="Starting random seed."),
) -> None:
    start_time = datetime.datetime.now()
    seeds = [start_seed + i for i in range(n_repeats)]  # Different seed per repeat
    results = []

    print("Using device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    for repnum, seed in enumerate(seeds, start=1):
        print(f"=== Repeat {repnum}/{n_repeats} (seed={seed}) ===")
        for task in tasks:
            print(f"=== Task: {task} ===")

            data, data_meta = load_data(task)

            print("Num train samples:", len(data["train"]))
            print("Num validation samples:", len(data["validation"]))

            for method in methods:
                print(f"--- Method: {method} ---")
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
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(results_df)
    return results_df


if __name__ == "__main__":
    app()
