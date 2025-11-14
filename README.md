# Reproducibility Challenge

Seminars in Data Science 2025, Group F

License: MIT

## Running scripts

We recomend running the script with Docker. 

To reproduce the study, run:
```bash
docker compose run -it app python -m main
```

For more help, run:
```bash
docker compose run -it app python -m main --help
```


## Understanding the code

The code can be run using `main.py`, which relies on `reproducibility_challenge/data.py` to load the data using HuggingFace datasets[^1], and on `reproducibility_challenge/train.py` to train the model according to the AdaptersHub documentation[^2] using the parameters given in `_get_adapter_config` of `main.py`. The function `_compute_metrics` in `train.py` computes the accuracy as the proportion of correct predictions. Results are saved in `main_results.csv` and used in this report to compare with Table 2 from the paper.

To run the job on the HPC cluster, we defined `main.job`. We have committed the final results to `data/main_results.csv`, which are analyzed using `notebooks/main_analysis.ipynb`.

[^1]: https://huggingface.co/docs/datasets/en/index  
[^2]: https://docs.adapterhub.ml/


