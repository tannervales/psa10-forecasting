# PSA10 Forecasting

Forecast next-step PSA 10 price return using short price-history windows plus
static population and demand signals. Writes forecasts and evaluation metrics
to Google Sheets, and prints metrics to stdout.

## Repo layout
- `src/forecast_psa10_to_sheets.py`: trains models with a time holdout and
  uploads forecasts + metrics to a Google Sheet.
- `src/evaluate_out_of_card.py`: evaluates out-of-card generalization over
  5 random held-out card splits; reports mean and 95% CI; writes JSON summary.
- `results/`: captured run logs used for resume metrics.
- `src/config.py.example`: safe template (no secrets). Copy to `src/config.py`.

## Setup
1) Create a Google service account and download its JSON key.
2) `cp src/config.py.example src/config.py`
3) Edit `src/config.py`:
   - set `SERVICE_ACCOUNT_FILE` to your JSON key path
   - set `SPREADSHEET_NAME` to your spreadsheet name
4) Install deps:
   - `pip install -r requirements.txt`

## Reproduce my runs
Time holdout run:
- `python src/forecast_psa10_to_sheets.py > results/time_holdout_run.txt 2>&1`

Out-of-card evaluation:
- `python src/evaluate_out_of_card.py > results/out_of_card_run.txt 2>&1`

## Reported results
See:
- `results/time_holdout_run.txt`
- `results/out_of_card_run.txt`
