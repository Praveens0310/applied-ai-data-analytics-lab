from analytics_lab import *
import pytest
df = make_data()
def test_profile(): assert duckdb_profile(df)[0]["n"].sum() == 2000
def test_regression(): assert regression(df).rsquared > 0.4
def test_tuning(): assert tune_classifier(df)[0] > 0.6
def test_anomalies(): assert anomalies(df) > 0
def test_index(): assert len(composite_index(df)) == 4
def test_safe_sql_ok(): assert len(safe_sql(df, "SELECT * FROM biz LIMIT 3")) == 3
def test_safe_sql_blocks_write():
    try:
        safe_sql(df, "DELETE FROM biz"); assert False
    except ValueError: pass
