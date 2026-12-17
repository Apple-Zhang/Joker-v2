import argparse
import json
import sqlite3
from pathlib import Path


def _merge(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _overlap_ns(first, second):
    first = _merge(first)
    second = _merge(second)
    total = 0
    i = j = 0
    while i < len(first) and j < len(second):
        total += max(0, min(first[i][1], second[j][1]) - max(first[i][0], second[j][0]))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return total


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
        select copyKind,streamId,count(*),sum(bytes),sum(end-start)
        from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<=?
        group by copyKind,streamId order by copyKind,streamId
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
    copy_intervals = db.execute(
        "select start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where start>=? and start<=?",
        (start, end),
    ).fetchall()
    kernel_intervals = db.execute(
        "select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>=? and start<=?",
        (start, end),
    ).fetchall()
    h2d_intervals = [(begin, finish) for begin, finish, kind in copy_intervals if kind == 1]
    h2d_total = sum(finish - begin for begin, finish in _merge(h2d_intervals))
    overlap = _overlap_ns(h2d_intervals, kernel_intervals)
    result = {
        "range": args.range,
        "range_ns": end - start,
        "h2d_compute_overlap_ns": overlap,
        "h2d_timeline_ns": h2d_total,
        "h2d_compute_overlap_percent": 100 * overlap / max(h2d_total, 1),
        "api": [
            {"name": name, "count": count, "total_ns": total}
            for name, count, total in api_rows
        ],
        "memcpy": [
            {"copy_kind": kind, "stream_id": stream, "count": count, "bytes": nbytes, "total_ns": total}
            for kind, stream, count, nbytes, total in memcpy_rows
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
    print("H2D/compute overlap:", {key: result[key] for key in (
        "h2d_compute_overlap_ns", "h2d_timeline_ns", "h2d_compute_overlap_percent"
    )})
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
