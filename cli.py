"""
Usage:
> python -m cli --help

"""

# noqa: ANN201
import typer

app = typer.Typer()


@app.command()
def table2(name: str = typer.Argument(..., help="Your name")) -> None:
    print(f"Hello {name}")


if __name__ == "__main__":
    app()
