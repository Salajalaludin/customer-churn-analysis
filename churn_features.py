"""Build churn features from the KKBox files without using information from the future.

Each label file covers the memberships that expire in one month. A user churns when no
renewal follows within 30 days of that expiry, so every feature must stop before the
first day of that month.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

# label file -> first day of the month in which the memberships expire
LABEL_MONTHS = {"train.csv": "2017-02-01", "train_v2.csv": "2017-03-01"}
WINDOW_DAYS = 180

NO_PAYMENT = f"None in {WINDOW_DAYS} days"
STATUS_ORDER = ["Auto-renewal", "Manual renewal", "Cancelled", NO_PAYMENT]
TREND_ORDER = ["No activity", "Dropped >50%", "Dropped 10-50%", "Stable (+/-10%)", "Increased >10%", "New activity"]
NUMERIC = [
    "bd", "tenure", "total_renewals", "avg_plan_duration", "avg_discount_amount", "discount_frequency",
    "num_payment_methods", "total_listening_days", "total_secs_accumulated", "recent_secs", "previous_secs",
    "activity_change", "days_since_last_listen", "has_logs", "has_transactions",
]


def connect(data_dir, memory_limit="4GB", threads=4):
    """Open kkbox.duckdb in data_dir, creating it from the CSV files on the first call.

    user_logs.csv has hundreds of millions of rows, so DuckDB streams it from disk and
    keeps only labelled users and the days that a feature window can reach.
    """
    data_dir = Path(data_dir)
    db, unfinished = data_dir / "kkbox.duckdb", data_dir / "kkbox.building.duckdb"
    if not db.exists():
        unfinished.unlink(missing_ok=True)
        with _open(unfinished, data_dir, memory_limit, threads) as con:
            _load_csv(con, data_dir)
        unfinished.rename(db)
    return _open(db, data_dir, memory_limit, threads)


def _open(db, data_dir, memory_limit, threads):
    con = duckdb.connect(str(db))
    con.execute(f"SET memory_limit='{memory_limit}'; SET threads={threads}; SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{(data_dir / 'duckdb_tmp').as_posix()}'")
    return con


def _load_csv(con, data_dir):
    def files(*names):
        missing = [n for n in names if not (data_dir / n).exists()]
        if missing:
            raise FileNotFoundError(f"Missing in {data_dir}: {', '.join(missing)}")
        return "[" + ", ".join(f"'{(data_dir / n).as_posix()}'" for n in names) + "]"

    def date(col):
        return f"strptime(CAST({col} AS VARCHAR), '%Y%m%d')::DATE"

    first_day = min(pd.Timestamp(d) for d in LABEL_MONTHS.values()) - pd.Timedelta(days=WINDOW_DAYS)
    labels = " UNION ALL ".join(
        f"SELECT '{name}' AS label_file, msno, is_churn FROM read_csv({files(name)})" for name in LABEL_MONTHS)
    con.execute(f"""
        CREATE TABLE raw_labels AS {labels};
        CREATE TABLE users AS SELECT msno, ROW_NUMBER() OVER (ORDER BY msno)::INT AS id
            FROM (SELECT DISTINCT msno FROM raw_labels);
        CREATE TABLE labels AS SELECT label_file, id, is_churn FROM raw_labels JOIN users USING (msno);
        DROP TABLE raw_labels;
        CREATE TABLE members AS
            SELECT id, city, bd, gender, registered_via, {date('registration_init_time')} AS registered_on
            FROM read_csv({files('members_v3.csv')}) JOIN users USING (msno);
        -- The two releases overlap, so identical rows are kept once.
        CREATE TABLE transactions AS
            SELECT DISTINCT id, payment_method_id, payment_plan_days, plan_list_price, actual_amount_paid,
                   is_auto_renew, is_cancel, {date('transaction_date')} AS transaction_date,
                   {date('membership_expire_date')} AS membership_expire_date
            FROM read_csv({files('transactions.csv', 'transactions_v2.csv')}, union_by_name=true) JOIN users USING (msno);
        -- total_secs contains impossible values: a day has 86,400 seconds.
        CREATE TABLE user_logs AS
            SELECT id, {date('date')} AS day,
                   CASE WHEN total_secs BETWEEN 0 AND 86400 THEN total_secs END::FLOAT AS secs
            FROM read_csv({files('user_logs.csv', 'user_logs_v2.csv')}, union_by_name=true,
                          types={{'date': 'INTEGER', 'total_secs': 'DOUBLE'}}) JOIN users USING (msno)
            WHERE date >= {first_day:%Y%m%d};
    """)


def build_features(con, label_file, cutoff=None):
    """One row per user in label_file, using only records dated before cutoff.

    cutoff defaults to the first day of the expiry month. Passing a later date
    reproduces the leakage and is only meant for measuring it.
    """
    cutoff = pd.Timestamp(cutoff or LABEL_MONTHS[label_file]).date()
    df = con.execute(f"""
        WITH target AS (SELECT id, is_churn FROM labels WHERE label_file = $label_file), tx AS (
            SELECT t.* FROM transactions t SEMI JOIN target USING (id)
            WHERE transaction_date < $cutoff AND transaction_date >= $cutoff - {WINDOW_DAYS}
        ), tx_user AS (
            SELECT id, COUNT(*) AS total_renewals, AVG(payment_plan_days) AS avg_plan_duration,
                   AVG(GREATEST(plan_list_price - actual_amount_paid, 0)) AS avg_discount_amount,
                   AVG((plan_list_price > actual_amount_paid)::INT) AS discount_frequency,
                   COUNT(DISTINCT payment_method_id) AS num_payment_methods
            FROM tx WHERE NOT is_cancel::BOOLEAN GROUP BY id
        ), method AS (
            SELECT id, payment_method_id AS favorite_payment_method FROM tx
            GROUP BY id, payment_method_id
            QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY COUNT(*) DESC, MAX(transaction_date) DESC,
                                       payment_method_id) = 1
        ), latest AS (
            -- Subscription status after the last transaction; a cancellation follows a payment on the same day.
            SELECT id, CASE WHEN is_cancel::BOOLEAN THEN 'Cancelled' WHEN is_auto_renew::BOOLEAN THEN 'Auto-renewal'
                            ELSE 'Manual renewal' END AS subscription_status
            FROM tx QUALIFY ROW_NUMBER() OVER (PARTITION BY id ORDER BY transaction_date DESC, is_cancel DESC,
                                               membership_expire_date DESC, is_auto_renew DESC) = 1
        ), logs AS (
            SELECT id, COUNT(DISTINCT day) AS total_listening_days, SUM(secs) AS total_secs_accumulated,
                   COALESCE(SUM(secs) FILTER (day >= $cutoff - 30), 0) AS recent_secs,
                   COALESCE(SUM(secs) FILTER (day < $cutoff - 30 AND day >= $cutoff - 60), 0) AS previous_secs,
                   $cutoff - MAX(day) AS days_since_last_listen
            FROM user_logs SEMI JOIN target USING (id)
            WHERE day < $cutoff AND day >= $cutoff - {WINDOW_DAYS} GROUP BY id
        )
        SELECT users.msno, l.is_churn, m.city, m.bd, m.gender, m.registered_via,
               CASE WHEN m.registered_on < $cutoff THEN $cutoff - m.registered_on END AS tenure,
               tx_user.* EXCLUDE (id), method.favorite_payment_method, latest.subscription_status, logs.* EXCLUDE (id)
        FROM target l JOIN users USING (id) LEFT JOIN members m USING (id) LEFT JOIN tx_user USING (id)
        LEFT JOIN method USING (id) LEFT JOIN latest USING (id) LEFT JOIN logs USING (id)
        ORDER BY users.msno
    """, {"cutoff": cutoff, "label_file": label_file}).df()
    return _clean(df)


def _clean(df):
    df["has_logs"] = df["total_listening_days"].notna().astype(int)
    df["has_transactions"] = df["total_renewals"].notna().astype(int)
    df["bd"] = df["bd"].where(df["bd"].between(13, 95))
    df["gender"] = df["gender"].fillna("unknown")
    for col, missing in [("city", "No record"), ("registered_via", "No record"), ("favorite_payment_method", NO_PAYMENT)]:
        df[col] = df[col].map(lambda v: missing if pd.isna(v) else str(int(v))).astype(str)
    df["subscription_status"] = df["subscription_status"].fillna(NO_PAYMENT)
    df["days_since_last_listen"] = df["days_since_last_listen"].fillna(WINDOW_DAYS)
    zero = ["total_renewals", "avg_plan_duration", "avg_discount_amount", "discount_frequency", "num_payment_methods",
            "total_listening_days", "total_secs_accumulated", "recent_secs", "previous_secs"]
    df[zero] = df[zero].fillna(0)
    # Bounded between -1 (stopped) and 1 (started), so it has no extreme outliers.
    total = df["recent_secs"] + df["previous_secs"]
    df["activity_change"] = ((df["recent_secs"] - df["previous_secs"]) / total.where(total > 0)).fillna(0)
    ratio = df["recent_secs"] / df["previous_secs"].where(df["previous_secs"] > 0)
    df["trend_category"] = np.select(
        [total == 0, df["previous_secs"] == 0, ratio < 0.5, ratio < 0.9, ratio <= 1.1],
        ["No activity", "New activity", "Dropped >50%", "Dropped 10-50%", "Stable (+/-10%)"], "Increased >10%")
    return df


def design_matrix(df, columns=None, status=True):
    """Numeric features plus one column per payment method (the ID is a code, not a quantity) and status."""
    parts = [df[NUMERIC].astype("float32"), pd.get_dummies(df["favorite_payment_method"], prefix="pay", dtype="float32")]
    if status:
        parts.append(pd.get_dummies(df["subscription_status"], prefix="status", dtype="float32"))
    X = pd.concat(parts, axis=1)
    return X if columns is None else X.reindex(columns=columns, fill_value=0.0)


def best_f1_threshold(y, p, grid=np.arange(0.05, 0.96, 0.01)):
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p), "Threshold": threshold,
            "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "Flagged": float(pred.mean())}
