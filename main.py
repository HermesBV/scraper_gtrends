import argparse
import hashlib
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from pytrends.request import TrendReq


KEYWORDS = [
        "incertidumbre",
    "futuro incierto",
    "miedo al futuro",
    "miedo a lo que viene",
    "que va a pasar",
    "no se que hacer",
    "todo va a empeorar",
    "preocupacion",
    "miedo",
    "ansiedad",
    "angustia",
    "estres",
    "desesperacion",
    "panico",
    "temor",
    "nervios",
    "intranquilidad",
    "inseguridad",
    "no puedo dormir",
    "ataque de panico",
    "miedo a perder el trabajo",
    "conseguir trabajo",
    "trabajo",
    "miedo a quedarse sin trabajo",
    "inseguridad laboral",
    "que estudiar",
    "emigrar",
    "irse del pais",
    "donde vivir",
    "como prepararse para una crisis",
    "crisis",
]

GOOGLE_TRENDS_MIN_DATE = "2004-01-01"
DEFAULT_GEO = "AR"
DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_CACHE_DIR = "outputs/cache"


@dataclass
class WindowResult:
    keyword: str
    window_number: int
    start: pd.Timestamp
    end: pd.Timestamp
    data: pd.DataFrame


@dataclass
class KeywordResult:
    keyword: str
    monthly_data: pd.DataFrame
    max_before_rebase: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download aggregated Google Trends data for Argentina and save an "
            "Excel file. Each keyword is queried individually, so values are "
            "not comparable across keywords."
        )
    )
    parser.add_argument(
        "--start",
        default=GOOGLE_TRENDS_MIN_DATE,
        help="Start date in YYYY-MM-DD format. Google Trends starts in 2004.",
    )
    parser.add_argument(
        "--end",
        default=datetime.today().strftime("%Y-%m-%d"),
        help="End date in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--geo",
        default=DEFAULT_GEO,
        help="Google Trends geo code. Use AR for Argentina.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where the Excel output will be saved.",
    )
    parser.add_argument(
        "--cache-dir",
        default=DEFAULT_CACHE_DIR,
        help="Directory used to cache each keyword/window request.",
    )
    parser.add_argument(
        "--window-years",
        type=int,
        default=5,
        help="Years per Google Trends request window.",
    )
    parser.add_argument(
        "--overlap-days",
        type=int,
        default=180,
        help="Overlap between windows, used to stitch each keyword over time.",
    )
    parser.add_argument(
        "--sleep-min",
        type=float,
        default=5.0,
        help="Minimum seconds to wait between Google Trends requests.",
    )
    parser.add_argument(
        "--sleep-max",
        type=float,
        default=10.0,
        help="Maximum seconds to wait between Google Trends requests.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Attempts per Google Trends request before failing.",
    )
    return parser.parse_args()


def effective_date_range(start: str, end: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    start_date = max(pd.Timestamp(start), pd.Timestamp(GOOGLE_TRENDS_MIN_DATE))
    end_date = pd.Timestamp(end)

    if end_date < start_date:
        raise ValueError("End date must be on or after start date.")

    return start_date.normalize(), end_date.normalize()


def build_windows(
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    window_years: int,
    overlap_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if window_years < 1:
        raise ValueError("window-years must be at least 1.")
    if overlap_days < 0:
        raise ValueError("overlap-days cannot be negative.")

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    current_start = start_date

    while current_start <= end_date:
        current_end = min(
            current_start + pd.DateOffset(years=window_years) - pd.Timedelta(days=1),
            end_date,
        )
        windows.append((current_start, current_end))

        if current_end >= end_date:
            break

        next_start = current_end - pd.Timedelta(days=max(overlap_days - 1, 0))
        current_start = max(next_start, current_start + pd.Timedelta(days=1))

    return windows


def make_trends_client() -> TrendReq:
    return TrendReq(
        hl="es-AR",
        tz=180,
        timeout=(10, 30),
        retries=0,
        backoff_factor=0,
    )


def cache_path_for(
    cache_dir: Path,
    keyword: str,
    window_number: int,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Path:
    keyword_hash = hashlib.sha1(keyword.encode("utf-8")).hexdigest()[:12]
    filename = (
        f"keyword_{keyword_hash}_window_{window_number}_"
        f"{start_date:%Y%m%d}_{end_date:%Y%m%d}.csv"
    )
    return cache_dir / filename


def load_cached_window(
    cache_dir: Path,
    keyword: str,
    window_number: int,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> WindowResult | None:
    path = cache_path_for(cache_dir, keyword, window_number, start_date, end_date)
    if not path.exists():
        return None

    data = pd.read_csv(path)
    data["date"] = pd.to_datetime(data["date"])
    data = data.set_index("date")
    data["isPartial"] = data["isPartial"].astype(bool)
    print(f"Using cached keyword {keyword!r}, window {window_number}: {path}")
    return WindowResult(
        keyword=keyword,
        window_number=window_number,
        start=start_date,
        end=end_date,
        data=data[[keyword, "isPartial"]],
    )


def save_cached_window(
    cache_dir: Path,
    result: WindowResult,
) -> None:
    if result.data.empty:
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path_for(
        cache_dir,
        result.keyword,
        result.window_number,
        result.start,
        result.end,
    )
    output = result.data.reset_index()
    output["date"] = pd.to_datetime(output["date"]).dt.strftime("%Y-%m-%d")
    output.to_csv(path, index=False, encoding="utf-8-sig")


def fetch_window(
    client: TrendReq,
    keyword: str,
    window_number: int,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    geo: str,
    retries: int,
    sleep_min: float,
    sleep_max: float,
    cache_dir: Path,
) -> WindowResult:
    cached = load_cached_window(
        cache_dir=cache_dir,
        keyword=keyword,
        window_number=window_number,
        start_date=start_date,
        end_date=end_date,
    )
    if cached is not None:
        return cached

    timeframe = f"{start_date:%Y-%m-%d} {end_date:%Y-%m-%d}"

    for attempt in range(1, retries + 1):
        try:
            print(
                f"Fetching keyword {keyword!r}, window {window_number}: "
                f"{timeframe}, geo={geo}"
            )
            client.build_payload([keyword], cat=0, timeframe=timeframe, geo=geo, gprop="")
            data = client.interest_over_time()

            if data.empty:
                print(f"Keyword {keyword!r}, window {window_number} returned no data.")
                return WindowResult(
                    keyword=keyword,
                    window_number=window_number,
                    start=start_date,
                    end=end_date,
                    data=data,
                )

            data = data.copy()
            data.index = pd.to_datetime(data.index)
            data = data[(data.index >= start_date) & (data.index <= end_date)]

            if "isPartial" not in data.columns:
                data["isPartial"] = False

            data = data[[keyword, "isPartial"]]
            result = WindowResult(
                keyword=keyword,
                window_number=window_number,
                start=start_date,
                end=end_date,
                data=data,
            )
            save_cached_window(cache_dir, result)
            return result
        except Exception as exc:
            if attempt >= retries:
                raise
            delay = random.uniform(sleep_min, sleep_max) * attempt
            if "429" in str(exc) or "Too Many" in str(exc):
                delay = max(delay, 75.0 * attempt)
            print(
                f"Keyword {keyword!r}, window {window_number} failed on attempt "
                f"{attempt}/{retries}: {exc}. Retrying in {delay:.1f}s."
            )
            time.sleep(delay)

    raise RuntimeError(f"Keyword {keyword!r}, window {window_number} failed.")


def fetch_all_windows(
    keywords: list[str],
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    geo: str,
    retries: int,
    sleep_min: float,
    sleep_max: float,
    cache_dir: Path,
) -> list[WindowResult]:
    client = make_trends_client()
    results: list[WindowResult] = []
    total_requests = len(keywords) * len(windows)
    request_number = 0

    for keyword in keywords:
        for window_number, (start_date, end_date) in enumerate(windows, start=1):
            request_number += 1
            result = fetch_window(
                client=client,
                keyword=keyword,
                window_number=window_number,
                start_date=start_date,
                end_date=end_date,
                geo=geo,
                retries=retries,
                sleep_min=sleep_min,
                sleep_max=sleep_max,
                cache_dir=cache_dir,
            )
            if not result.data.empty:
                results.append(result)

            if request_number < total_requests:
                delay = random.uniform(sleep_min, sleep_max)
                print(f"Waiting {delay:.1f}s before the next request.")
                time.sleep(delay)

    return results


def calculate_window_scale(
    stitched: pd.DataFrame,
    current: pd.DataFrame,
    keyword: str,
) -> tuple[float, str, int]:
    common_dates = stitched.index.intersection(current.index)
    if common_dates.empty:
        return 1.0, "fallback_no_date_overlap", 0

    pairs = pd.concat(
        [
            stitched.loc[common_dates, keyword].rename("stitched"),
            current.loc[common_dates, keyword].rename("current"),
        ],
        axis=1,
    ).dropna()
    pairs = pairs[(pairs["stitched"] > 0) & (pairs["current"] > 0)]

    if pairs.empty:
        return 1.0, "fallback_no_positive_overlap", 0

    ratios = pairs["stitched"] / pairs["current"]
    return float(np.median(ratios)), "ok", int(len(pairs))


def combine_scaled_window(
    stitched: pd.DataFrame,
    current_scaled: pd.DataFrame,
    keyword: str,
) -> pd.DataFrame:
    all_dates = stitched.index.union(current_scaled.index).sort_values()
    combined = pd.DataFrame(index=all_dates)

    old_values = stitched[keyword].reindex(all_dates)
    new_values = current_scaled[keyword].reindex(all_dates)
    values = old_values.combine_first(new_values)
    both = old_values.notna() & new_values.notna()
    values.loc[both] = (old_values.loc[both] + new_values.loc[both]) / 2
    combined[keyword] = values

    old_partial = stitched["isPartial"].reindex(all_dates).fillna(False).astype(bool)
    new_partial = current_scaled["isPartial"].reindex(all_dates).fillna(False).astype(bool)
    combined["isPartial"] = old_partial | new_partial
    return combined


def stitch_keyword_windows(
    window_results: list[WindowResult],
    keyword: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    keyword_windows = sorted(
        [result for result in window_results if result.keyword == keyword],
        key=lambda result: result.start,
    )
    if not keyword_windows:
        return None, pd.DataFrame()

    stitched = keyword_windows[0].data.copy()
    scale_rows = [
        {
            "keyword": keyword,
            "window": keyword_windows[0].window_number,
            "start": f"{keyword_windows[0].start:%Y-%m-%d}",
            "end": f"{keyword_windows[0].end:%Y-%m-%d}",
            "scale_to_previous_window": 1.0,
            "status": "base_window",
            "positive_overlap_points": 0,
        }
    ]

    for window in keyword_windows[1:]:
        scale, status, overlap_points = calculate_window_scale(
            stitched=stitched,
            current=window.data,
            keyword=keyword,
        )
        current_scaled = window.data.copy()
        current_scaled[keyword] = current_scaled[keyword].astype(float) * scale
        stitched = combine_scaled_window(
            stitched=stitched,
            current_scaled=current_scaled,
            keyword=keyword,
        )
        scale_rows.append(
            {
                "keyword": keyword,
                "window": window.window_number,
                "start": f"{window.start:%Y-%m-%d}",
                "end": f"{window.end:%Y-%m-%d}",
                "scale_to_previous_window": scale,
                "status": status,
                "positive_overlap_points": overlap_points,
            }
        )

    return stitched, pd.DataFrame(scale_rows)


def to_individual_monthly(
    stitched: pd.DataFrame,
    keyword: str,
) -> KeywordResult:
    monthly_values = stitched[keyword].astype(float).resample("MS").mean()
    monthly_partial = stitched["isPartial"].resample("MS").max().fillna(False).astype(bool)
    monthly = pd.DataFrame(
        {
            keyword: monthly_values,
            "isPartial": monthly_partial,
        }
    ).dropna(subset=[keyword])

    max_before_rebase = float(monthly[keyword].max(skipna=True))
    if max_before_rebase > 0:
        monthly[keyword] = (monthly[keyword] / max_before_rebase) * 100

    return KeywordResult(
        keyword=keyword,
        monthly_data=monthly,
        max_before_rebase=max_before_rebase,
    )


def build_keyword_results(
    window_results: list[WindowResult],
    keywords: list[str],
) -> tuple[list[KeywordResult], pd.DataFrame]:
    keyword_results: list[KeywordResult] = []
    scale_frames: list[pd.DataFrame] = []

    for keyword in keywords:
        stitched, scales = stitch_keyword_windows(
            window_results=window_results,
            keyword=keyword,
        )
        if stitched is None:
            continue
        keyword_results.append(to_individual_monthly(stitched, keyword))
        if not scales.empty:
            scale_frames.append(scales)

    window_scales = (
        pd.concat(scale_frames, ignore_index=True)
        if scale_frames
        else pd.DataFrame(
            columns=[
                "keyword",
                "window",
                "start",
                "end",
                "scale_to_previous_window",
                "status",
                "positive_overlap_points",
            ]
        )
    )
    return keyword_results, window_scales


def make_monthly_wide(
    keyword_results: list[KeywordResult],
    keywords: list[str],
) -> pd.DataFrame:
    all_dates = sorted(
        {
            date
            for result in keyword_results
            for date in result.monthly_data.index
        }
    )
    wide = pd.DataFrame(index=pd.DatetimeIndex(all_dates, name="date"))

    result_by_keyword = {result.keyword: result for result in keyword_results}
    for keyword in keywords:
        result = result_by_keyword.get(keyword)
        if result is None:
            wide[keyword] = np.nan
            continue
        wide[keyword] = result.monthly_data[keyword].reindex(wide.index)

    return wide.sort_index()


def make_monthly_long(keyword_results: list[KeywordResult]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for result in keyword_results:
        keyword = result.keyword
        frame = pd.DataFrame(
            {
                "date": result.monthly_data.index,
                "keyword": keyword,
                "interest_index_0_100": result.monthly_data[keyword].astype(float).values,
                "is_partial": result.monthly_data["isPartial"].astype(bool).values,
            }
        )
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=["date", "keyword", "interest_index_0_100", "is_partial"]
        )

    return pd.concat(frames, ignore_index=True)


def make_keyword_summary(keyword_results: list[KeywordResult]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for result in keyword_results:
        series = result.monthly_data[result.keyword]
        rows.append(
            {
                "keyword": result.keyword,
                "first_month": f"{series.index.min():%Y-%m-%d}",
                "last_month": f"{series.index.max():%Y-%m-%d}",
                "months": int(series.notna().sum()),
                "nonzero_months": int(series.gt(0).sum()),
                "max_index": float(series.max(skipna=True)),
                "max_before_final_rebase": result.max_before_rebase,
            }
        )

    return pd.DataFrame(rows)


def infer_frequency(index: pd.Index) -> str:
    if len(index) < 2:
        return "unknown"

    dates = pd.Series(pd.to_datetime(index).sort_values())
    median_days = dates.diff().dropna().dt.days.median()

    if median_days <= 2:
        return "daily"
    if median_days <= 10:
        return "weekly"
    if 25 <= median_days <= 35:
        return "monthly"
    if 350 <= median_days <= 380:
        return "annual"
    return f"median_{median_days:.0f}_days"


def output_frame_from_index(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.reset_index()
    frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    return frame


def format_dates(frame: pd.DataFrame, column: str = "date") -> pd.DataFrame:
    output = frame.copy()
    if column in output.columns and not output.empty:
        output[column] = pd.to_datetime(output[column]).dt.strftime("%Y-%m-%d")
    return output


def format_workbook(xlsx_path: Path) -> None:
    from openpyxl import load_workbook

    workbook = load_workbook(xlsx_path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)

    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for column_index, column_cells in enumerate(worksheet.columns, start=1):
            max_length = 0
            for cell in column_cells:
                if cell.value is not None:
                    max_length = max(max_length, len(str(cell.value)))
                cell.alignment = Alignment(vertical="top", wrap_text=False)

            width = min(max(max_length + 2, 12), 60)
            worksheet.column_dimensions[get_column_letter(column_index)].width = width

    workbook.save(xlsx_path)


def build_metadata(
    args: argparse.Namespace,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
    window_results: list[WindowResult],
    monthly_wide: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        ("generated_at", datetime.now().isoformat(timespec="seconds")),
        ("geo", args.geo),
        ("requested_start", args.start),
        ("effective_start", f"{start_date:%Y-%m-%d}"),
        ("end", f"{end_date:%Y-%m-%d}"),
        ("output_frequency", infer_frequency(monthly_wide.index)),
        ("keywords_requested", len(KEYWORDS)),
        ("windows_requested_per_keyword", len(windows)),
        ("requests_expected", len(KEYWORDS) * len(windows)),
        ("requests_returned", len(window_results)),
        ("window_years", args.window_years),
        ("overlap_days", args.overlap_days),
        (
            "comparison_note",
            (
                "Each keyword was queried individually. Values are comparable "
                "over time within the same keyword, but they are not comparable "
                "between different keywords."
            ),
        ),
        (
            "index_note",
            (
                "For each keyword, 100 is that keyword's own historical peak "
                "in this output. A value of 50 means roughly half of that "
                "keyword's own peak interest, not half of another keyword."
            ),
        ),
        (
            "frequency_note",
            (
                "The script queries overlapping multi-year windows and "
                "aggregates Google Trends data to monthly means."
            ),
        ),
    ]
    return pd.DataFrame(rows, columns=["field", "value"])


def save_excel(
    monthly_wide: pd.DataFrame,
    monthly_long: pd.DataFrame,
    keyword_summary: pd.DataFrame,
    window_scales: pd.DataFrame,
    metadata: pd.DataFrame,
    keywords: list[str],
    output_dir: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = output_dir / f"google_trends_ar_individual_monthly_{timestamp}.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        output_frame_from_index(monthly_wide).to_excel(
            writer,
            sheet_name="monthly_wide",
            index=False,
        )
        format_dates(monthly_long).to_excel(
            writer,
            sheet_name="monthly_long",
            index=False,
        )
        keyword_summary.to_excel(writer, sheet_name="keyword_summary", index=False)
        window_scales.to_excel(writer, sheet_name="window_scales", index=False)
        pd.DataFrame({"keyword": keywords}).to_excel(
            writer,
            sheet_name="keywords",
            index=False,
        )
        metadata.to_excel(writer, sheet_name="metadata", index=False)

    format_workbook(xlsx_path)
    return xlsx_path


def main() -> int:
    args = parse_args()
    start_date, end_date = effective_date_range(args.start, args.end)
    windows = build_windows(
        start_date=start_date,
        end_date=end_date,
        window_years=args.window_years,
        overlap_days=args.overlap_days,
    )

    print(f"Using effective date range: {start_date:%Y-%m-%d} {end_date:%Y-%m-%d}")
    print(f"Using geo: {args.geo}")
    print("Mode: each keyword is queried individually.")
    print(f"Keywords: {len(KEYWORDS)}")
    print(f"Windows per keyword: {len(windows)}")
    print(f"Total Google Trends requests: {len(KEYWORDS) * len(windows)}")

    window_results = fetch_all_windows(
        keywords=KEYWORDS,
        windows=windows,
        geo=args.geo,
        retries=args.retries,
        sleep_min=args.sleep_min,
        sleep_max=args.sleep_max,
        cache_dir=Path(args.cache_dir),
    )
    if not window_results:
        print("No Google Trends data was returned.", file=sys.stderr)
        return 1

    keyword_results, window_scales = build_keyword_results(
        window_results=window_results,
        keywords=KEYWORDS,
    )
    monthly_wide = make_monthly_wide(keyword_results, KEYWORDS)
    monthly_long = make_monthly_long(keyword_results)
    keyword_summary = make_keyword_summary(keyword_results)
    metadata = build_metadata(
        args=args,
        start_date=start_date,
        end_date=end_date,
        windows=windows,
        window_results=window_results,
        monthly_wide=monthly_wide,
    )
    xlsx_path = save_excel(
        monthly_wide=monthly_wide,
        monthly_long=monthly_long,
        keyword_summary=keyword_summary,
        window_scales=window_scales,
        metadata=metadata,
        keywords=KEYWORDS,
        output_dir=Path(args.output_dir),
    )

    print("\nDone.")
    print(f"Rows: {len(monthly_wide)}")
    print(f"Frequency returned: {infer_frequency(monthly_wide.index)}")
    print(f"excel: {xlsx_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
