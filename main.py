"""
Usage:
> python -m main --help

"""

# noqa: ANN201
import typer

from reproducibility_challenge.data import load_datasets

app = typer.Typer()


@app.command()
def table2() -> None:
    data = load_datasets()
    print("MNLI samples:", len(data["mnli"]))
    print("SST2 samples:", len(data["sst2"]))


if __name__ == "__main__":
    app()
