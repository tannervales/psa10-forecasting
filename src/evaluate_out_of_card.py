"""
**************************************************************
 *
 *                 evaluate_out_of_card.py
 *
 *     Assignment: PSA10 Forecasting
 *     Authors:    Tanner Vales
 *     Date:       2026-01-15
 *
 *     Out of card evaluation: hold out entire cards (no leakage),
 *     train on remaining cards, test on the last step per held out
 *     card, and summarize metrics across splits with 95% CIs.
 *
 **************************************************************
"""

import json
import math

import numpy as np

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forecast_psa10_to_sheets import build_training_data
from forecast_psa10_to_sheets import load_price_history_sheet
from forecast_psa10_to_sheets import train_torch_mlp
from forecast_psa10_to_sheets import LOOKBACK
from forecast_psa10_to_sheets import MAX_POINTS
from forecast_psa10_to_sheets import RANDOM_SEED


T_CRIT_DF4_95 = 2.7764451051977987


def mean_ci_95(values):
    """
    ********** mean_ci_95 **********
     *
     * Compute mean and an approximate 95% confidence interval for a
     * list of values.
     *
     * Parameters:
     *      values: iterable of numeric values; non-finite values are
     *              ignored
     *
     * Return:
     *      (mean, (lo, hi)) where lo/hi define a 95% CI
     *
     * Expects:
     *      values may be empty
     *
     * Notes:
     *      For n==5 uses a df=4 two sided t critical value; otherwise
     *      uses 1.96 for a normal approximation.
     ****************************
    """
    vals = np.array([v for v in values if np.isfinite(v)], dtype=float)
    n = vals.size

    if n == 0:
        return float("nan"), (float("nan"), float("nan"))

    m = float(vals.mean())
    if n == 1:
        return m, (float("nan"), float("nan"))

    s = float(vals.std(ddof=1))
    se = s / math.sqrt(n)

    if n == 5:
        half = T_CRIT_DF4_95 * se
    else:
        half = 1.96 * se

    return m, (m - half, m + half)


def fit_and_eval_sklearn(
    X_train,
    yret_train,
    yup_train,
    X_test,
    yret_test,
    yup_test,
):
    """
    ********** fit_and_eval_sklearn **********
     *
     * Fit the scikit learn baselines and evaluate on a held out set.
     *
     * Parameters:
     *      X_train: training feature matrix
     *      yret_train: training return labels (float)
     *      yup_train: training up labels (0/1)
     *      X_test: test feature matrix
     *      yret_test: test return labels (float)
     *      yup_test: test up labels (0/1)
     *
     * Return:
     *      dict of evaluation metrics: MAE, RMSE, accuracy, ROC AUC
     *
     * Expects:
     *      X_train and X_test are non-empty and have the same number
     *      of columns
     *
     * Notes:
     *      Uses gradient boosting for return regression and logistic
     *      regression for up classification.
     ****************************
    """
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
    try:
        auc = float(roc_auc_score(yup_test, prob_up))
    except Exception:
        auc = float("nan")

    return {
        "mae_return": mae,
        "rmse_return": rmse,
        "auc_up": auc,
    }


def main(n_splits=5, test_frac=0.2):
    """
    ********** main **********
     *
     * Run out of card evaluation across multiple random splits and
     * write results to a JSON file.
     *
     * Parameters:
     *      n_splits: number of card-level splits to evaluate
     *      test_frac: fraction of cards to hold out per split
     *
     * Return:
     *      None
     *
     * Expects:
     *      Google Sheets access is configured and the source sheet
     *      contains valid rows
     *
     * Notes:
     *      For each split, trains on earlier steps from train cards
     *      and evaluates on the last step from held out test cards.
     ****************************
    """
    rows = load_price_history_sheet()
    if not rows:
        raise RuntimeError("No valid rows loaded from the sheet.")

    n_cards = len(rows)
    rng = np.random.default_rng(RANDOM_SEED)
    per_split = []

    for split_idx in range(n_splits):
        perm = rng.permutation(n_cards)
        n_test = int(round(test_frac * n_cards))

        test_idx = set(perm[:n_test].tolist())
        train_rows = [r for i, r in enumerate(rows) if i not in test_idx]
        test_rows = [r for i, r in enumerate(rows) if i in test_idx]

        Xtr, yret_tr, yup_tr, meta_tr = build_training_data(train_rows)
        Xte, yret_te, yup_te, meta_te = build_training_data(test_rows)

        tr_steps = np.array([m[1] for m in meta_tr], dtype=int)
        te_steps = np.array([m[1] for m in meta_te], dtype=int)

        train_mask = tr_steps < (MAX_POINTS - 1)
        test_mask = te_steps == (MAX_POINTS - 1)

        X_train = Xtr[train_mask]
        yret_train = yret_tr[train_mask]
        yup_train = yup_tr[train_mask]

        X_test = Xte[test_mask]
        yret_test = yret_te[test_mask]
        yup_test = yup_te[test_mask]

        if X_train.shape[0] == 0 or X_test.shape[0] == 0:
            msg = "Empty train or test after filtering; check settings."
            raise RuntimeError(msg)

        sk = fit_and_eval_sklearn(
            X_train,
            yret_train,
            yup_train,
            X_test,
            yret_test,
            yup_test,
        )

        tm = train_torch_mlp(
            X_train,
            yret_train,
            yup_train,
            X_test,
            yret_test,
            yup_test,
            seed=RANDOM_SEED + split_idx,
        )

        row = {
            "split": split_idx + 1,
            "n_train_samples": int(X_train.shape[0]),
            "n_test_cards": int(X_test.shape[0]),
            "sklearn_auc": sk["auc_up"],
            "sklearn_mae": sk["mae_return"],
            "torch_auc": tm["torch_mlp_auc_up"],
            "torch_mae": tm["torch_mlp_mae_return"],
        }
        per_split.append(row)

        line = (
            f"Split {row['split']}: test_cards={row['n_test_cards']}; "
            f"sklearn AUC={row['sklearn_auc']:.4f}, "
            f"MAE={row['sklearn_mae']:.4f}; "
            f"torch AUC={row['torch_auc']:.4f}, "
            f"MAE={row['torch_mae']:.4f}"
        )
        print(line)

    sk_auc_vals = [r["sklearn_auc"] for r in per_split]
    sk_mae_vals = [r["sklearn_mae"] for r in per_split]
    th_auc_vals = [r["torch_auc"] for r in per_split]
    th_mae_vals = [r["torch_mae"] for r in per_split]

    sk_auc_mean, sk_auc_ci = mean_ci_95(sk_auc_vals)
    sk_mae_mean, sk_mae_ci = mean_ci_95(sk_mae_vals)
    th_auc_mean, th_auc_ci = mean_ci_95(th_auc_vals)
    th_mae_mean, th_mae_ci = mean_ci_95(th_mae_vals)

    summary = {
        "n_splits": n_splits,
        "test_frac": test_frac,
        "lookback": LOOKBACK,
        "max_points": MAX_POINTS,
        "sklearn_auc_mean": sk_auc_mean,
        "sklearn_auc_ci95": sk_auc_ci,
        "sklearn_mae_mean": sk_mae_mean,
        "sklearn_mae_ci95": sk_mae_ci,
        "torch_auc_mean": th_auc_mean,
        "torch_auc_ci95": th_auc_ci,
        "torch_mae_mean": th_mae_mean,
        "torch_mae_ci95": th_mae_ci,
        "per_split": per_split,
    }

    print("")
    print("Summary across splits (mean, 95% CI):")
    print(
        f"sklearn AUC: {sk_auc_mean:.4f}  "
        f"CI [{sk_auc_ci[0]:.4f}, {sk_auc_ci[1]:.4f}]"
    )
    print(
        f"sklearn MAE: {sk_mae_mean:.4f}  "
        f"CI [{sk_mae_ci[0]:.4f}, {sk_mae_ci[1]:.4f}]"
    )
    print(
        f"torch   AUC: {th_auc_mean:.4f}  "
        f"CI [{th_auc_ci[0]:.4f}, {th_auc_ci[1]:.4f}]"
    )
    print(
        f"torch   MAE: {th_mae_mean:.4f}  "
        f"CI [{th_mae_ci[0]:.4f}, {th_mae_ci[1]:.4f}]"
    )

    with open("out_of_card_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("")
    print("Wrote out_of_card_results.json")


if __name__ == "__main__":
    main(n_splits=5, test_frac=0.2)
