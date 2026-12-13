"""Applied AI & data analytics lab: DuckDB profiling, statistical analysis,
scikit-learn modelling with Optuna tuning, anomaly detection, composite index,
and a secure read-only SQL guard. Synthetic business dataset (seeded)."""
import re
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import cross_val_score
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
rng = np.random.default_rng(42)


def make_data(n=2000):
    region = rng.choice(["North", "South", "East", "West"], n)
    spend = rng.gamma(2.0, 60, n)
    visits = rng.poisson(6, n)
    tenure = rng.integers(1, 48, n)
    noise = rng.normal(0, 18, n)
    revenue = 40 + 1.8 * spend + 9 * visits + 1.2 * tenure + noise
    churn = (rng.random(n) < 1 / (1 + np.exp(-(0.02 * spend - 0.25 * visits + 2.2)))).astype(int)
    df = pd.DataFrame(dict(region=region, spend=spend, visits=visits,
                           tenure_months=tenure, revenue=revenue, churn=churn))
    df.loc[rng.choice(n, 15, replace=False), "revenue"] *= 6  # injected anomalies
    return df


def duckdb_profile(df):
    con = duckdb.connect()
    con.register("biz", df)
    out = con.execute("""
        SELECT region, COUNT(*) n, ROUND(AVG(revenue),1) avg_rev,
               ROUND(AVG(churn),3) churn_rate
        FROM biz GROUP BY region ORDER BY avg_rev DESC""").fetchdf()
    dupes = con.execute("SELECT COUNT(*) - COUNT(DISTINCT (spend,visits,tenure_months)) FROM biz").fetchone()[0]
    return out, int(dupes)


def regression(df):
    X = sm.add_constant(df[["spend", "visits", "tenure_months"]])
    model = sm.OLS(df["revenue"], X).fit(cov_type="HC3")
    return model


def group_test(df):
    a = df[df.region == "North"]["revenue"]; b = df[df.region == "South"]["revenue"]
    return stats.ttest_ind(a, b, equal_var=False)


def tune_classifier(df):
    X = df[["spend", "visits", "tenure_months"]]; y = df["churn"]
    def objective(trial):
        clf = HistGradientBoostingClassifier(
            max_depth=trial.suggest_int("max_depth", 2, 6),
            learning_rate=trial.suggest_float("lr", 0.03, 0.3, log=True),
            max_iter=trial.suggest_int("max_iter", 80, 300))
        return cross_val_score(clf, X, y, cv=3, scoring="roc_auc").mean()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=1))
    study.optimize(objective, n_trials=15)
    return study.best_value, study.best_params


def anomalies(df):
    iso = IsolationForest(contamination=0.01, random_state=0)
    flags = iso.fit_predict(df[["spend", "visits", "revenue"]])
    return int((flags == -1).sum())


def composite_index(df):
    z = (df[["revenue", "visits", "tenure_months"]] -
         df[["revenue", "visits", "tenure_months"]].mean()) / df[["revenue", "visits", "tenure_months"]].std()
    df = df.assign(health_index=(0.5 * z.revenue + 0.3 * z.visits + 0.2 * z.tenure_months).round(3))
    return df.groupby("region")["health_index"].mean().sort_values(ascending=False)


_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|copy|pragma)\b", re.I)

def safe_sql(df, query):
    """Secure read-only SQL: single SELECT only, no write/DDL keywords."""
    q = query.strip().rstrip(";")
    if ";" in q or not q.lower().startswith("select") or _FORBIDDEN.search(q):
        raise ValueError("Only a single read-only SELECT is allowed")
    con = duckdb.connect(); con.register("biz", df)
    return con.execute(q).fetchdf()


if __name__ == "__main__":
    df = make_data()
    print(duckdb_profile(df)[0]); print("dupes:", duckdb_profile(df)[1])
    m = regression(df); print(f"OLS R2={m.rsquared:.3f} spend coef={m.params['spend']:.2f} p={m.pvalues['spend']:.2g}")
    print("t-test p:", round(group_test(df).pvalue, 4))
    auc, params = tune_classifier(df); print(f"Optuna best AUC={auc:.3f}", params)
    print("anomalies flagged:", anomalies(df))
    print(composite_index(df))
    print(safe_sql(df, "SELECT region, COUNT(*) n FROM biz GROUP BY region"))
