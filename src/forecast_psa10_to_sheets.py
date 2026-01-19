"""
**************************************************************
 *
 *             forecast_psa10_to_sheets.py
 *
 *     Assignment: PSA10 Forecasting
 *     Authors:    Tanner Vales
 *     Date:       2026-01-15
 *
 *     End to end pipeline:
 *       - Load PSA10 and raw price histories from Google Sheets
 *       - Build sliding window features
 *       - Train baselines and a small PyTorch MLP baseline
 *       - Forecast next step PSA10 and upload ranked results
 *
 **************************************************************
"""

import ast
import math
from dataclasses import dataclass
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import gspread
import numpy as np
import pandas as pd
from google.oauth2.service_account import Credentials

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import LOOKBACK
from config import MAX_POINTS
from config import OUTPUT_SHEET_INDEX
from config import RANDOM_SEED
from config import SERVICE_ACCOUNT_FILE
from config import SOURCE_SHEET_INDEX
from config import SPREADSHEET_NAME


def train_torch_mlp(
    X_train,
    yret_train,
    yup_train,
    X_test,
    yret_test,
    yup_test,
    seed=0,
):
    """
    ********** train_torch_mlp **********
     *
     * Train a simple PyTorch MLP baseline with two heads:
     * return regression and up/down classification.
     *
     * Parameters:
     *      X_train: training feature matrix
     *      yret_train: training return labels (float)
     *      yup_train: training up labels (0/1)
     *      X_test: test feature matrix
     *      yret_test: test return labels (float)
     *      yup_test: test up labels (0/1)
     *      seed: random seed for reproducibility
     *
     * Return:
     *      dict with MAE, RMSE for return and accuracy, AUC for up
     *
     * Expects:
     *      X_train and X_test are non-empty and have the same number
     *      of columns
     *
     * Notes:
     *      Runs on CPU; uses StandardScaler and Adam optimizer.
     ****************************
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(seed)
    np.random.seed(seed)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train).astype(np.float32)
    Xte = scaler.transform(X_test).astype(np.float32)

    yret_tr = yret_train.astype(np.float32)
    yup_tr = yup_train.astype(np.float32)
    yret_te = yret_test.astype(np.float32)
    yup_te = yup_test.astype(np.int32)

    Xtr_t = torch.from_numpy(Xtr)
    Xte_t = torch.from_numpy(Xte)
    yret_tr_t = torch.from_numpy(yret_tr).view(-1, 1)
    yup_tr_t = torch.from_numpy(yup_tr).view(-1, 1)

    in_dim = Xtr.shape[1]

    class MLP(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, 32),
                nn.ReLU(),
            )
            self.ret_head = nn.Linear(32, 1)
            self.up_head = nn.Linear(32, 1)

        def forward(self, x):
            h = self.net(x)
            ret = self.ret_head(h)
            up_logit = self.up_head(h)
            return ret, up_logit

    model = MLP(in_dim)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_ret = nn.MSELoss()
    loss_up = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(300):
        opt.zero_grad()
        pred_ret, pred_up_logit = model(Xtr_t)
        loss = loss_ret(pred_ret, yret_tr_t)
        loss = loss + 0.5 * loss_up(pred_up_logit, yup_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        pred_ret, up_logit = model(Xte_t)
        pred_ret = pred_ret.squeeze(1).cpu().numpy()
        prob_up = torch.sigmoid(up_logit).squeeze(1).cpu().numpy()

    mae = float(mean_absolute_error(yret_te, pred_ret))
    rmse = float(math.sqrt(mean_squared_error(yret_te, pred_ret)))

    pred_up = (prob_up >= 0.5).astype(int)
    acc = float(accuracy_score(yup_te, pred_up))
    try:
        auc = float(roc_auc_score(yup_te, prob_up))
    except Exception:
        auc = float("nan")

    return {
        "torch_mlp_mae_return": mae,
        "torch_mlp_rmse_return": rmse,
        "torch_mlp_acc_up": acc,
        "torch_mlp_auc_up": auc,
    }


def _norm_header(h: str) -> str:
    """
    ********** _norm_header **********
     *
     * Normalize a column header for case-insensitive matching.
     *
     * Parameters:
     *      h: header string
     *
     * Return:
     *      normalized header string
     *
     * Expects:
     *      h may be None or empty
     *
     * Notes:
     *      Strips whitespace and lowercases.
     ****************************
    """
    return (h or "").strip().lower()


def _safe_float(x: Any) -> Optional[float]:
    """
    ********** _safe_float **********
     *
     * Parse a value into a float, returning None when missing or
     * invalid.
     *
     * Parameters:
     *      x: value to parse
     *
     * Return:
     *      float value or None
     *
     * Expects:
     *      x may be numeric, string, or None
     *
     * Notes:
     *      Treats "" and "X" as missing and removes commas.
     ****************************
    """
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)

    s = str(x).strip()
    if s == "" or s.upper() == "X":
        return None

    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _parse_list_cell(cell: Any) -> Optional[List[float]]:
    """
    ********** _parse_list_cell **********
     *
     * Parse a Google Sheets cell that contains a Python list literal,
     * such as "[5.12, 5.0, 5.41]".
     *
     * Parameters:
     *      cell: raw cell value
     *
     * Return:
     *      list of floats or None
     *
     * Expects:
     *      cell may be string, numeric, or None
     *
     * Notes:
     *      Returns None if parsing fails or any element is invalid.
     ****************************
    """
    if cell is None:
        return None

    s = str(cell).strip()
    if s == "" or s.upper() == "X":
        return None

    try:
        val = ast.literal_eval(s)
        if not isinstance(val, list):
            return None

        out: List[float] = []
        for v in val:
            fv = _safe_float(v)
            if fv is None:
                return None
            out.append(fv)
        return out
    except Exception:
        return None


def _slope(y: np.ndarray) -> float:
    """
    ********** _slope **********
     *
     * Compute least squares slope of a series versus its index.
     *
     * Parameters:
     *      y: numpy array of values
     *
     * Return:
     *      slope as a float
     *
     * Expects:
     *      y is a 1D numpy array
     *
     * Notes:
     *      Returns 0.0 for length < 2 or degenerate cases.
     ****************************
    """
    if y.size < 2:
        return 0.0

    x = np.arange(y.size, dtype=float)
    x_mean = x.mean()
    y_mean = y.mean()

    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0

    num = ((x - x_mean) * (y - y_mean)).sum()
    return float(num / denom)


def _returns(series: np.ndarray) -> np.ndarray:
    """
    ********** _returns **********
     *
     * Compute simple returns r_t = (p_t / p_{t-1}) - 1.
     *
     * Parameters:
     *      series: numpy array of price levels
     *
     * Return:
     *      numpy array of returns, length len(series) - 1
     *
     * Expects:
     *      series is a 1D numpy array
     *
     * Notes:
     *      Protects against division by zero with a small epsilon.
     ****************************
    """
    if series.size < 2:
        return np.array([], dtype=float)

    prev = series[:-1]
    cur = series[1:]
    prev = np.where(prev == 0, 1e-9, prev)
    return (cur / prev) - 1.0


@dataclass
class CardRow:
    set_name: str
    card_name: str
    card_number: str
    psa10_count: float
    total_population: float
    ratio: float
    demand: float
    raw_hist: List[float]
    psa_hist: List[float]


def load_price_history_sheet() -> List[CardRow]:
    """
    ********** load_price_history_sheet **********
     *
     * Load card rows from the configured Google Sheet and parse
     * required columns into typed fields.
     *
     * Parameters:
     *      None
     *
     * Return:
     *      list of CardRow entries
     *
     * Expects:
     *      Service account credentials and spreadsheet access are
     *      configured; required columns exist.
     *
     * Notes:
     *      Truncates histories to MAX_POINTS and drops rows that do
     *      not have enough points.
     ****************************
    """
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE,
        scopes=scopes,
    )
    client = gspread.authorize(creds)

    ss = client.open(SPREADSHEET_NAME)
    ws = ss.get_worksheet(SOURCE_SHEET_INDEX)

    values = ws.get_all_values()
    if not values or len(values) < 2:
        return []

    headers = values[0]
    header_map = {_norm_header(h): idx for idx, h in enumerate(headers)}

    def get_cell(row: List[str], key: str) -> str:
        idx = header_map.get(_norm_header(key))
        if idx is None or idx >= len(row):
            return ""
        return row[idx]

    required = [
        "Set Name",
        "Card Name",
        "Card Number",
        "PSA 10 Count",
        "Total Population",
        "Ratio",
        "Price History",
        "PSA10 History",
        "demand column",
    ]
    for r in required:
        if _norm_header(r) not in header_map:
            raise RuntimeError(f"Missing required column: {r}")

    out: List[CardRow] = []
    for row in values[1:]:
        set_name = get_cell(row, "Set Name").strip()
        card_name = get_cell(row, "Card Name").strip()
        card_number = get_cell(row, "Card Number").strip()

        psa10_count = _safe_float(get_cell(row, "PSA 10 Count"))
        total_population = _safe_float(get_cell(row, "Total Population"))
        ratio = _safe_float(get_cell(row, "Ratio"))
        demand = _safe_float(get_cell(row, "demand column"))

        raw_hist = _parse_list_cell(get_cell(row, "Price History"))
        psa_hist = _parse_list_cell(get_cell(row, "PSA10 History"))

        if not set_name or not card_name or not card_number:
            continue
        if psa10_count is None or total_population is None:
            continue
        if ratio is None or demand is None:
            continue
        if raw_hist is None or psa_hist is None:
            continue

        raw_hist = raw_hist[:MAX_POINTS]
        psa_hist = psa_hist[:MAX_POINTS]

        if len(raw_hist) < MAX_POINTS or len(psa_hist) < MAX_POINTS:
            continue

        out.append(
            CardRow(
                set_name=set_name,
                card_name=card_name,
                card_number=card_number,
                psa10_count=float(psa10_count),
                total_population=float(total_population),
                ratio=float(ratio),
                demand=float(demand),
                raw_hist=raw_hist,
                psa_hist=psa_hist,
            )
        )

    return out


def featurize_window(
    psa_window: np.ndarray,
    raw_window: np.ndarray,
    psa10_count: float,
    total_pop: float,
    ratio: float,
    demand: float,
) -> np.ndarray:
    """
    ********** featurize_window **********
     *
     * Convert a LOOKBACK sized window into a feature vector.
     *
     * Parameters:
     *      psa_window: PSA10 price window of length LOOKBACK
     *      raw_window: raw price window of length LOOKBACK
     *      psa10_count: PSA10 population count for the card
     *      total_pop: total population for the card
     *      ratio: PSA10 ratio feature
     *      demand: demand score feature
     *
     * Return:
     *      1D numpy array of engineered features
     *
     * Expects:
     *      windows have length LOOKBACK
     *
     * Notes:
     *      Includes levels, momentum, rolling stats, trend, and
     *      static population signals.
     ****************************
    """
    psa_rets = _returns(psa_window)
    raw_rets = _returns(raw_window)

    feats: List[float] = []

    feats += [float(psa_window[-1]), float(raw_window[-1])]

    feats += [
        float(psa_window[-1] / (psa_window[-2] or 1e-9) - 1.0),
        float(raw_window[-1] / (raw_window[-2] or 1e-9) - 1.0),
    ]

    feats += [
        float(psa_rets.mean()) if psa_rets.size else 0.0,
        float(psa_rets.std(ddof=0)) if psa_rets.size else 0.0,
        float(raw_rets.mean()) if raw_rets.size else 0.0,
        float(raw_rets.std(ddof=0)) if raw_rets.size else 0.0,
    ]

    feats += [_slope(psa_window), _slope(raw_window)]

    feats += [
        float(psa_window[-1] - psa_window.mean()),
        float(raw_window[-1] - raw_window.mean()),
    ]

    feats += [
        float(psa10_count),
        float(total_pop),
        float(ratio),
        float(demand),
    ]

    return np.array(feats, dtype=float)


def build_training_data(
    rows: List[CardRow],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """
    ********** build_training_data **********
     *
     * Build a supervised dataset by sliding a LOOKBACK window over
     * each card's first MAX_POINTS history.
     *
     * Parameters:
     *      rows: list of CardRow entries
     *
     * Return:
     *      (X, y_ret, y_up, meta) where:
     *        X is feature matrix
     *        y_ret is next step return (float)
     *        y_up is 1 if return > 0 else 0
     *        meta holds (row_index, step_i)
     *
     * Expects:
     *      Each row has at least MAX_POINTS in both histories
     *
     * Notes:
     *      For each i in [LOOKBACK .. MAX_POINTS-1], features come
     *      from [i-LOOKBACK .. i-1] and label is return (i-1 -> i).
     ****************************
    """
    X_list: List[np.ndarray] = []
    y_return: List[float] = []
    y_up: List[int] = []
    meta: List[Tuple[int, int]] = []

    for r_idx, r in enumerate(rows):
        psa = np.array(r.psa_hist[:MAX_POINTS], dtype=float)
        raw = np.array(r.raw_hist[:MAX_POINTS], dtype=float)

        for i in range(LOOKBACK, MAX_POINTS):
            psa_window = psa[i - LOOKBACK:i]
            raw_window = raw[i - LOOKBACK:i]

            if psa_window.size != LOOKBACK or raw_window.size != LOOKBACK:
                continue

            prev = psa[i - 1] or 1e-9
            cur = psa[i]
            ret = (cur / prev) - 1.0

            x = featurize_window(
                psa_window=psa_window,
                raw_window=raw_window,
                psa10_count=r.psa10_count,
                total_pop=r.total_population,
                ratio=r.ratio,
                demand=r.demand,
            )

            X_list.append(x)
            y_return.append(float(ret))
            y_up.append(1 if ret > 0 else 0)
            meta.append((r_idx, i))

    if X_list:
        X = np.vstack(X_list)
    else:
        X = np.zeros((0, 1), dtype=float)

    y_ret = np.array(y_return, dtype=float)
    y_up_arr = np.array(y_up, dtype=int)
    return X, y_ret, y_up_arr, meta


def train_models(
    X: np.ndarray,
    y_ret: np.ndarray,
    y_up: np.ndarray,
    meta: List[Tuple[int, int]],
):
    """
    ********** train_models **********
     *
     * Train models and compute metrics on a time holdout.
     *
     * Parameters:
     *      X: full feature matrix
     *      y_ret: return labels
     *      y_up: up labels
     *      meta: list of (row_index, step_i)
     *
     * Return:
     *      (reg, clf, metrics) for the regressor, classifier, and a
     *      dict of evaluation metrics
     *
     * Expects:
     *      X has at least one row
     *
     * Notes:
     *      Uses step_i == MAX_POINTS-1 as the test set across cards.
     *      Adds PyTorch MLP metrics to the returned metrics dict.
     ****************************
    """
    if X.shape[0] == 0:
        msg = "No training rows produced. Check your sheet data."
        raise RuntimeError(msg)

    step_i = np.array([m[1] for m in meta], dtype=int)
    is_test = step_i == (MAX_POINTS - 1)

    X_train, X_test = X[~is_test], X[is_test]
    yret_train, yret_test = y_ret[~is_test], y_ret[is_test]
    yup_train, yup_test = y_up[~is_test], y_up[is_test]

    reg = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        max_iter=400,
        random_state=RANDOM_SEED,
    )
    reg.fit(X_train, yret_train)

    clf = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=2000,
                                      random_state=RANDOM_SEED)),
        ]
    )
    clf.fit(X_train, yup_train)

    pred_ret = reg.predict(X_test)
    mae = float(mean_absolute_error(yret_test, pred_ret))
    rmse = float(math.sqrt(mean_squared_error(yret_test, pred_ret)))

    prob_up = clf.predict_proba(X_test)[:, 1]
    pred_up = (prob_up >= 0.5).astype(int)
    acc = float(accuracy_score(yup_test, pred_up))
    try:
        auc = float(roc_auc_score(yup_test, prob_up))
    except Exception:
        auc = float("nan")

    metrics: Dict[str, Any] = {
        "n_samples": int(X.shape[0]),
        "n_cards_test": int(X_test.shape[0]),
        "mae_return": mae,
        "rmse_return": rmse,
        "acc_up": acc,
        "auc_up": auc,
    }

    try:
        torch_metrics = train_torch_mlp(
            X_train,
            yret_train,
            yup_train,
            X_test,
            yret_test,
            yup_test,
            seed=RANDOM_SEED,
        )
    except Exception as e:
        torch_metrics = {"torch_mlp_error": str(e)}

    metrics.update(torch_metrics)
    return reg, clf, metrics


def forecast_next(rows: List[CardRow], reg, clf) -> pd.DataFrame:
    """
    ********** forecast_next **********
     *
     * Forecast the next step PSA10 return and up probability for each
     * card using its last LOOKBACK points within the first MAX_POINTS.
     *
     * Parameters:
     *      rows: list of CardRow entries
     *      reg: fitted return regressor
     *      clf: fitted up classifier
     *
     * Return:
     *      pandas DataFrame of per-card forecasts and metadata
     *
     * Expects:
     *      rows contain valid histories; reg and clf are trained
     *
     * Notes:
     *      Predicted next PSA10 is last_psa * (1 + predicted_return).
     ****************************
    """
    recs: List[Dict[str, Any]] = []

    for r in rows:
        psa = np.array(r.psa_hist[:MAX_POINTS], dtype=float)
        raw = np.array(r.raw_hist[:MAX_POINTS], dtype=float)

        psa_window = psa[MAX_POINTS - LOOKBACK:MAX_POINTS]
        raw_window = raw[MAX_POINTS - LOOKBACK:MAX_POINTS]

        x = featurize_window(
            psa_window=psa_window,
            raw_window=raw_window,
            psa10_count=r.psa10_count,
            total_pop=r.total_population,
            ratio=r.ratio,
            demand=r.demand,
        ).reshape(1, -1)

        pred_ret = float(reg.predict(x)[0])
        prob_up = float(clf.predict_proba(x)[0, 1])

        last_psa = float(psa[-1])
        pred_next_psa = last_psa * (1.0 + pred_ret)

        recs.append(
            {
                "Set Name": r.set_name,
                "Card Name": r.card_name,
                "Card Number": r.card_number,
                "PSA10 Last": round(last_psa, 2),
                "Pred Next Return %": round(100.0 * pred_ret, 2),
                "Pred Next PSA10": round(pred_next_psa, 2),
                "Prob Up": round(prob_up, 3),
                "PSA 10 Count": int(r.psa10_count),
                "Total Population": int(r.total_population),
                "Ratio": round(r.ratio, 4),
                "Demand": round(r.demand, 3),
            }
        )

    df = pd.DataFrame(recs)
    df.sort_values(
        by=["Prob Up", "Pred Next Return %"],
        ascending=False,
        inplace=True,
    )
    return df


def upload_to_sheet11(df: pd.DataFrame, metrics: Dict[str, Any]) -> None:
    """
    ********** upload_to_sheet11 **********
     *
     * Upload summary metrics and forecast table to the output sheet.
     *
     * Parameters:
     *      df: forecast DataFrame to upload
     *      metrics: metrics dict to write into a header block
     *
     * Return:
     *      None
     *
     * Expects:
     *      Google Sheets access is configured; output worksheet exists
     *
     * Notes:
     *      Clears the output sheet, writes a header block, then writes
     *      the DataFrame as a table.
     ****************************
    """
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE,
        scopes=scopes,
    )
    client = gspread.authorize(creds)
    ss = client.open(SPREADSHEET_NAME)
    out_ws = ss.get_worksheet(OUTPUT_SHEET_INDEX)

    max_rows = out_ws.row_count
    out_ws.batch_clear([f"A1:Z{max_rows}"])

    header_lines = [
        ["Model", "PSA10 next step return forecast"],
        ["Lookback", str(LOOKBACK)],
        ["Max points used", str(MAX_POINTS)],
        ["Train samples", str(metrics.get("n_samples", ""))],
        ["Test cards", str(metrics.get("n_cards_test", ""))],
        ["MAE return", str(metrics.get("mae_return", ""))],
        ["RMSE return", str(metrics.get("rmse_return", ""))],
        ["Up accuracy", str(metrics.get("acc_up", ""))],
        ["Up AUC", str(metrics.get("auc_up", ""))],
        ["Torch MLP MAE return", str(metrics.get("torch_mlp_mae_return",
                                                 ""))],
        ["Torch MLP RMSE return", str(metrics.get("torch_mlp_rmse_return",
                                                  ""))],
        ["Torch MLP Up accuracy", str(metrics.get("torch_mlp_acc_up",
                                                  ""))],
        ["Torch MLP Up AUC", str(metrics.get("torch_mlp_auc_up", ""))],
        [],
    ]

    out_ws.update(values=header_lines, range_name="A1")

    table_start_row = len(header_lines) + 1
    values = [df.columns.tolist()] + df.values.tolist()
    out_ws.update(values=values, range_name=f"A{table_start_row}")


def main():
    """
    ********** main **********
     *
     * Run the full pipeline: load rows, build training data, train
     * models, forecast next step, and upload results.
     *
     * Parameters:
     *      None
     *
     * Return:
     *      None
     *
     * Expects:
     *      Config values are valid and the Google Sheet is accessible
     *
     * Notes:
     *      Prints metrics and the top forecasts to stdout.
     ****************************
    """
    rows = load_price_history_sheet()
    if not rows:
        raise RuntimeError("No valid rows loaded from the price sheet.")

    X, y_ret, y_up, meta = build_training_data(rows)
    reg, clf, metrics = train_models(X, y_ret, y_up, meta)

    df_forecast = forecast_next(rows, reg, clf)
    upload_to_sheet11(df_forecast, metrics)

    print("Done.")
    print("Metrics:", metrics)
    print("Top 10 forecasts:")
    top10 = df_forecast.head(10).to_string(index=False)
    print(top10)


if __name__ == "__main__":
    main()
