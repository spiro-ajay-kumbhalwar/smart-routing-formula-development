# STAGE 00 — download people-waiting snapshots from S3 into input_files/ for ANY date / time range you choose.
#   S3 : s3://spiro-dataeng-dev-landing/data/people_waiting_at_ss/run_date=YYYYMMDD/run_time=HHMM/<file>.parquet
#        (about 96 snapshots per day, one every 15 min; run_date and run_time are UTC; the feed covers several countries -
#         the pipeline keeps only the chosen country's own stations, so everything is downloaded as is)
#   OUT: input_files/people_waiting_at_ss/run_date=YYYYMMDD/run_time=HHMM/<file>.parquet   (same layout as S3)
#
# WHICH SNAPSHOTS - you choose, all times are UTC:
#   python 00_fetch_people_waiting.py --from "2026-09-18 13:00" --to "2026-09-18 18:00"   # an exact time window (inclusive)
#   python 00_fetch_people_waiting.py --from "2026-09-17 22:00" --to "2026-09-18 02:00"   # a window may cross midnight / several days
#   python 00_fetch_people_waiting.py --day 2026-09-18                                     # whole day(s); repeat --day for more
#   python 00_fetch_people_waiting.py                                                      # no option = the whole DAY set in config.py
#   add --dry-run to only LIST what would be downloaded.
# The pipeline takes, for each low-SOC event at time T, the latest snapshot at or before T. So start the window a little BEFORE
# the peak (at least one snapshot earlier, 30-60 min is safe) and end it at the peak end. The script prints a note if your window
# does not cover the peak of the COUNTRY/DAY set in config.py.
#
# CREDENTIALS are never stored in this file. Create a  .env  file in final_folder/  (see .env.example) with
#   AWS_ACCESS_KEY_ID=...   AWS_SECRET_ACCESS_KEY=...   (AWS_SESSION_TOKEN=... for temporary keys)   AWS_REGION=ap-south-1
# config.py loads it automatically. Real environment variables, an AWS_PROFILE from ~/.aws/credentials, or an IAM role work too.
# For production, use a separate script that picks credentials from AWS itself (see README) instead of a .env file.
#
# Safe to re-run: complete files are skipped, partial or damaged files are downloaded again.
import argparse, os, re, sys
import pandas as pd
import config as C

BUCKET = "spiro-dataeng-dev-landing"
PREFIX = "data/people_waiting_at_ss/"          # + run_date=YYYYMMDD/
REGION = os.environ.get("AWS_REGION", "ap-south-1")
_RT = re.compile(r"run_time=(\d{2})(\d{2})")

def get_client():
    import boto3
    s3 = boto3.client("s3", region_name=REGION)
    if boto3.Session().get_credentials() is None:
        raise SystemExit("00_fetch_people_waiting: no AWS credentials found.\n"
                         "  Create final_folder/.env (copy .env.example) with AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY,\n"
                         "  or set AWS_PROFILE=<profile from ~/.aws/credentials>, then run again.\n"
                         "  Credentials are deliberately NOT stored in the scripts.")
    return s3

def parse_utc(text):
    """'2026-09-18 13:00' -> Timestamp (UTC, tz-naive). A time zone in the text is converted to UTC."""
    try: t = pd.Timestamp(text)
    except Exception: raise SystemExit(f"cannot read the date/time '{text}' - use e.g. 2026-09-18 13:00 (UTC)")
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t

def download_window(s3, start, end, dest_root=None, bucket=BUCKET, prefix=PREFIX, dry_run=False):
    """Download every snapshot whose run date+time is within [start, end] (inclusive, UTC).
    -> (new, skipped, {run_time timestamp, ...}). dry_run: only list, nothing is downloaded."""
    dest_root = dest_root or os.path.join(C.INPUT_DIR, "people_waiting_at_ss")
    new = skipped = 0; seen = set()
    for day in pd.date_range(start.normalize(), end.normalize(), freq="D"):
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=f"{prefix}run_date={day:%Y%m%d}/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]; m = _RT.search(key)
                if not key.endswith(".parquet") or not m: continue
                ts = day + pd.Timedelta(hours=int(m.group(1)), minutes=int(m.group(2)))
                if not (start <= ts <= end): continue
                seen.add(ts)
                rel = key[len(prefix):]                                   # run_date=.../run_time=.../file.parquet
                local = os.path.join(dest_root, *rel.split("/"))
                if dry_run: continue
                if os.path.isfile(local) and os.path.getsize(local) == obj.get("Size", -1):
                    skipped += 1; continue
                os.makedirs(os.path.dirname(local), exist_ok=True)
                tmp = local + ".part"; s3.download_file(bucket, key, tmp); os.replace(tmp, local)   # no half-written files
                new += 1
    return new, skipped, seen

def download_day(s3, day, **kw):
    """Whole UTC day (00:00 - 23:59)."""
    day = pd.Timestamp(day).normalize()
    return download_window(s3, day, day + pd.Timedelta(hours=23, minutes=59), **kw)

def main():
    ap = argparse.ArgumentParser(description="Download people-waiting parquet snapshots from S3 for the date/time you choose (UTC).")
    ap.add_argument("--from", dest="t_from", help='start, UTC, e.g. "2026-09-18 13:00"')
    ap.add_argument("--to", dest="t_to", help='end (inclusive), UTC, e.g. "2026-09-18 18:00"')
    ap.add_argument("--day", action="append", help="whole UTC day YYYY-MM-DD; repeatable")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be downloaded")
    a = ap.parse_args()
    if (a.t_from is None) != (a.t_to is None): sys.exit("give BOTH --from and --to")
    if a.t_from and a.day: sys.exit("use either --from/--to or --day, not both")
    if a.t_from:
        s, e = parse_utc(a.t_from), parse_utc(a.t_to)
        if e < s: sys.exit("--to is earlier than --from")
        windows = [(s, e)]
    else:
        days = [pd.Timestamp(d).normalize() for d in a.day] if a.day else [C.DAY]
        windows = [(d, d + pd.Timedelta(hours=23, minutes=59)) for d in days]
    s3 = get_client()
    for s, e in windows:
        new, skipped, seen = download_window(s3, s, e, dry_run=a.dry_run)
        what = f"{s:%Y-%m-%d %H:%M} -> {e:%Y-%m-%d %H:%M} UTC"
        if a.dry_run: print(f"{what}: {len(seen)} snapshots would be downloaded" + (f" ({min(seen):%H:%M} .. {max(seen):%H:%M})" if seen else ""))
        else: print(f"{what}: {new} downloaded, {skipped} already present, {len(seen)} snapshots in the window")
        if not seen: print(f"   <-- NOTHING FOUND in s3://{BUCKET}/{PREFIX} for that window (check the dates and your permissions)")
        elif s.normalize() <= C.PEAK_START_UTC.normalize() <= e.normalize() and (min(seen) > C.PEAK_START_UTC or max(seen) < C.PEAK_END_UTC - pd.Timedelta(minutes=15)):
            print(f"   <-- NOTE: the peak of {C.COUNTRY} {C.DAY:%Y-%m-%d} is {C.PEAK_START_UTC:%H:%M}-{C.PEAK_END_UTC:%H:%M} UTC; the snapshots "
                  f"{min(seen):%H:%M}..{max(seen):%H:%M} do not fully cover it (start earlier than the peak, end at or after it).")
    print(f"files are in {os.path.join(C.INPUT_DIR, 'people_waiting_at_ss')}")

if __name__ == "__main__":
    main()
