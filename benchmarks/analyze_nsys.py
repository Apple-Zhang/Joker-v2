import argparse
import json
import sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--range", default="STEADY_STATE_25")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    db = sqlite3.connect(args.sqlite)
    start, end = db.execute(
        "select start,end from NVTX_EVENTS where text=?", (args.range,)
    ).fetchone()
    api_rows = db.execute(
        """
        select s.value, count(*), sum(r.end-r.start)
        from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id
        where r.start>=? and r.start<=?
        group by s.value order by sum(r.end-r.start) desc
        """,
        (start, end),
    ).fetchall()
    memcpy_rows = db.execute(
        """
        select copyKind,count(*),sum(bytes),sum(end-start)
        from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<=?
        group by copyKind order by copyKind
        """,
        (start, end),
    ).fetchall()
    kernel_rows = db.execute(
        """
        select s.value, count(*), sum(k.end-k.start), avg(k.end-k.start),
               sum(case when k.graphNodeId is not null and k.graphNodeId>0 then 1 else 0 end)
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id
        where k.start>=? and k.start<=?
        group by s.value order by sum(k.end-k.start) desc
        """,
        (start, end),
    ).fetchall()
    result = {
        "range": args.range,
        "range_ns": end - start,
        "api": [
            {"name": name, "count": count, "total_ns": total}
            for name, count, total in api_rows
        ],
        "memcpy": [
            {"copy_kind": kind, "count": count, "bytes": nbytes, "total_ns": total}
            for kind, count, nbytes, total in memcpy_rows
        ],
        "kernels": [
            {
                "name": name,
                "count": count,
                "total_ns": total,
                "mean_ns": mean,
                "graph_instances": graph_instances,
            }
            for name, count, total, mean, graph_instances in kernel_rows
        ],
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    print("API sync/copy/launch rows:")
    for row in result["api"]:
        if any(token in row["name"] for token in ("Synchronize", "Memcpy", "GraphLaunch")):
            print(row)
    print("Memcpy rows:")
    for row in result["memcpy"]:
        print(row)
    print("Top steady-state kernels:")
    for row in result["kernels"][:20]:
        print(row)


if __name__ == "__main__":
    main()
