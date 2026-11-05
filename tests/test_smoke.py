import duckdb


def test_duckdb_runs():
    con = duckdb.connect()
    assert con.execute("SELECT 42").fetchone() == (42,)
