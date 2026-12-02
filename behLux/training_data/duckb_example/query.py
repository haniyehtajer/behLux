"""Run SQL against a directory of flat Parquet files with DuckDB.

Every matching Parquet file is exposed as one table, so you can write normal
SQL (WHERE, JOIN, GROUP BY, ...) without loading anything into memory first.
DuckDB only reads the columns and row groups the query needs.

Examples
--------
    # Table name defaults to "gaia_source"
    uv run query.py "data/*.parquet" \
        "SELECT source_id, ra, dec, phot_g_mean_mag
         FROM gaia_source
         WHERE parallax > 10 AND phot_g_mean_mag < 12
         ORDER BY phot_g_mean_mag
         LIMIT 20"

    # Read the SQL from a file and write the result to Parquet
    uv run query.py "data/**/*.parquet" -f queries/nearby.sql -o nearby.parquet

    # See the columns available
    uv run query.py "data/*.parquet" --schema
"""

import argparse
import sys
from pathlib import Path

import duckdb


def connect(glob: str, table: str = "gaia_source", threads: int | None = None):
    con = duckdb.connect()
    if threads:
        con.execute(f"SET threads = {int(threads)}")
    # union_by_name tolerates files whose column order differs;
    # hive_partitioning picks up key=value directory names as columns.
    path = glob.replace("'", "''")  # views can't take bound parameters
    con.execute(
        f"""
        CREATE VIEW {table} AS
        SELECT * FROM read_parquet('{path}', union_by_name = true, hive_partitioning = true)
        """
    )
    return con


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("glob", help='Parquet path or glob, e.g. "data/*.parquet" (quote it)')
    p.add_argument("sql", nargs="?", help="SQL query string")
    p.add_argument("-f", "--file", type=Path, help="Read SQL from this file instead")
    p.add_argument("-t", "--table", default="gaia_source", help="Table name to use in SQL (default: gaia_source)")
    p.add_argument("-o", "--output", type=Path, help="Write result to .parquet or .csv instead of printing")
    p.add_argument("--schema", action="store_true", help="Print the column names and types, then exit")
    p.add_argument("--explain", action="store_true", help="Show the query plan instead of running it")
    p.add_argument("--threads", type=int, help="Limit DuckDB threads")
    args = p.parse_args(argv)

    con = connect(args.glob, args.table, args.threads)

    if args.schema:
        con.sql(f"DESCRIBE {args.table}").show(max_rows=10_000)
        return

    sql = args.file.read_text() if args.file else args.sql
    if not sql:
        p.error("give a SQL string or --file")

    if args.explain:
        print(con.sql(f"EXPLAIN {sql}").fetchall()[0][1])
        return

    rel = con.sql(sql)
    if args.output:
        suffix = args.output.suffix.lower()
        if suffix == ".parquet":
            rel.write_parquet(str(args.output))
        elif suffix == ".csv":
            rel.write_csv(str(args.output))
        else:
            p.error("output must end in .parquet or .csv")
        out = str(args.output).replace("'", "''")
        n = con.execute(f"SELECT count(*) FROM read_{suffix[1:]}('{out}')").fetchone()[0]
        print(f"wrote {n:,} rows to {args.output}", file=sys.stderr)
    else:
        rel.show(max_rows=100)


if __name__ == "__main__":
    main()
