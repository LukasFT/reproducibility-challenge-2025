"""
Usage:
> python -m main --help

"""

# noqa: ANN201
import typer

from reproducibility_challenge.data import load_data

app = typer.Typer()


@app.command()
def table2() -> None:
    data, metadata = load_data()
    print("MNLI samples:", len(data["mnli"]["train"]))
    print("SST2 samples:", len(data["sst2"]["train"]))


if __name__ == "__main__":
    app()
