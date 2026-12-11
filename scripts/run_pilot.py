"""
Pilot implementation of Methods v4 on Langdi Group (603726.SH, CSRC Decision [2023] 52).

Tests four procedural vulnerabilities before scaling to all CSRC cases:
1. Data pipeline and adjustment consistency (Eastmoney unadjusted vs. qfq vs. Yahoo Finance).
2. CSRC text-to-stage and single-day tactic coding (anti-circularity, 5-day baseline overlap, Step 6 data gaps).
3. Matched control stock selection and classification stability (Shenwan L2 vs. L1 peers, single control vs. peer median).
4. Amihud illiquidity sensitivity (mean vs. median, all days vs. excluding limit-up/down and CSRC-dated wash-trade days).
"""

from pathlib import Path
import json
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://quote.eastmoney.com/",
    "Connection": "close",
}

# CSRC Decision [2023] 52 coded dates (coded strictly from CSRC text before inspecting charts)
CSRC_META = {
    "case": "Langdi Group (603726.SH)",
    "decision_no": "CSRC [2023] 52",
    "manip_start": "2019-11-04",
    "manip_end": "2020-04-07",
    "stages": {
        "accumulation": ("2019-11-04", "2020-01-23"),
        "markup": ("2020-02-03", "2020-02-14"),
        "distribution": ("2020-02-17", "2020-04-07"),
    },
    "dated_limit_up": ["2020-02-12"],  # CSRC mentions 4 limit-up days total, only 2020-02-12 explicitly dated
    "dated_false_decl": [
        {"date": "2019-12-03", "stage": "accumulation", "sell_shares": 128600, "sell_amt_rmb": 2996500.0},
        {"date": "2019-12-06", "stage": "accumulation", "sell_shares": 27500, "sell_amt_rmb": 304800.0},
        {"date": "2020-01-22", "stage": "accumulation", "sell_shares": 76000, "sell_amt_rmb": 931000.0},
        {"date": "2020-02-07", "stage": "markup", "sell_shares": 1429177, "sell_amt_rmb": 25546093.04},
    ],
    "dated_wash_trade": ["2020-01-02"],  # 52 wash-trade days total; only 2020-01-02 explicitly dated (15.28% vol)
    "total_buy_shares": 36600040,
    "total_buy_amt": 579083266.49,
    "total_sell_shares": 36600040,
    "total_sell_amt": 628906814.94,
    "illegal_gains": 48804951.92,
}


def fetch_kline(symbol: str, cache_name: str, fq: str = "", beg: str = "2019-09-01", end: str = "2020-06-01") -> pd.DataFrame:
    cache_path = DATA_DIR / cache_name
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=["date"])

    url = f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={symbol},day,{beg},{end},320,{fq}"
    data = None
    for attempt in range(4):
        try:
            time.sleep(0.3)
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.0)
    key = "qfqday" if fq == "qfq" else "day"
    klines = data["data"][symbol][key]
    rows = []
    for p in klines:
        dt = p[0]
        if not (beg <= dt <= end):
            continue
        rows.append({
            "date": dt,
            "open": float(p[1]),
            "close": float(p[2]),
            "high": float(p[3]),
            "low": float(p[4]),
            "volume_shares": float(p[5]) * 100.0,
            "turnover_pct": float(p[7]) if len(p) > 7 and p[7] != "" else np.nan,
            "trading_value": float(p[8]) * 1e4 if len(p) > 8 and p[8] != "" else np.nan,
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change()
    df["pct_change_em"] = df["ret"] * 100.0
    # Amihud illiquidity: |daily return| / daily trading value (scaled by 1e8 = per 100M RMB)
    df["amihud_raw"] = df["ret"].abs() / df["trading_value"]
    df["amihud_1e8"] = df["amihud_raw"] * 1e8
    # Flag Shanghai Main Board 10% price limit days
    df["is_limit_up"] = df["pct_change_em"] >= 9.85
    df["is_limit_down"] = df["pct_change_em"] <= -9.85
    df["is_limit_day"] = df["is_limit_up"] | df["is_limit_down"]
    df.to_csv(cache_path, index=False)
    return df


def add_windows_and_market_adj(df: pd.DataFrame, idx_df: pd.DataFrame) -> pd.DataFrame:
    merged = df.merge(
        idx_df[["date", "close", "ret"]].rename(columns={"close": "idx_close", "ret": "idx_ret"}),
        on="date",
        how="left",
    )
    # Identify exact trading-day index of manip_start and manip_end
    start_dt = pd.Timestamp(CSRC_META["manip_start"])
    end_dt = pd.Timestamp(CSRC_META["manip_end"])
    start_pos = merged.index[merged["date"] == start_dt][0]
    end_pos = merged.index[merged["date"] == end_dt][0]

    pre_start = merged.loc[start_pos - 20, "date"]
    pre_end = merged.loc[start_pos - 1, "date"]
    post_start = merged.loc[end_pos + 1, "date"]
    post_end = merged.loc[end_pos + 20, "date"]

    def assign_window(d):
        if pre_start <= d <= pre_end:
            return "pre"
        if pd.Timestamp("2019-11-04") <= d <= pd.Timestamp("2020-01-23"):
            return "accumulation"
        if pd.Timestamp("2020-02-03") <= d <= pd.Timestamp("2020-02-14"):
            return "markup"
        if pd.Timestamp("2020-02-17") <= d <= pd.Timestamp("2020-04-07"):
            return "distribution"
        if post_start <= d <= post_end:
            return "post"
        return "outside"

    merged["window"] = merged["date"].apply(assign_window)
    # Market-adjusted price: (close / board_index), set to 100 on Day 1 of manipulation (2019-11-04)
    day1_ratio = merged.loc[start_pos, "close"] / merged.loc[start_pos, "idx_close"]
    merged["mkt_adj_price"] = (merged["close"] / merged["idx_close"]) / day1_ratio * 100.0
    return merged


def summarize_stage(df: pd.DataFrame, stage: str, exclude_dates=None, exclude_limits: bool = False) -> dict:
    sub = df[df["window"] == stage].copy()
    sub_all = sub.copy()
    if exclude_limits:
        sub = sub[~sub["is_limit_day"]]
    if exclude_dates:
        sub = sub[~sub["date"].dt.strftime("%Y-%m-%d").isin(exclude_dates)]
    return {
        "n_days": len(sub_all),
        "n_days_filtered": len(sub),
        "n_limit_days": int(sub_all["is_limit_day"].sum()),
        "n_limit_up": int(sub_all["is_limit_up"].sum()),
        "n_limit_down": int(sub_all["is_limit_down"].sum()),
        "close_mean": float(sub_all["close"].mean()),
        "close_end": float(sub_all["close"].iloc[-1]),
        "mkt_adj_mean": float(sub_all["mkt_adj_price"].mean()),
        "mkt_adj_start": float(sub_all["mkt_adj_price"].iloc[0]),
        "mkt_adj_end": float(sub_all["mkt_adj_price"].iloc[-1]),
        "turnover_mean": float(sub_all["turnover_pct"].mean()),
        "turnover_median": float(sub_all["turnover_pct"].median()),
        "amihud_mean": float(sub_all["amihud_1e8"].mean()),
        "amihud_median": float(sub_all["amihud_1e8"].median()),
        "amihud_mean_filt": float(sub["amihud_1e8"].mean()) if len(sub) else np.nan,
        "amihud_median_filt": float(sub["amihud_1e8"].median()) if len(sub) else np.nan,
    }


def main():
    # 1. Fetch & save data (cached per file)
    sse = fetch_kline("sh000001", "sse_index_000001.csv", fq="")
    langdi_unadj = fetch_kline("sh603726", "langdi_603726_unadj.csv", fq="")
    langdi_qfq = fetch_kline("sh603726", "langdi_603726_qfq.csv", fq="qfq")
    jinhai = fetch_kline("sh603311", "jinhai_603311_unadj.csv", fq="")   # Shenwan L2 match (+2.2%)
    chunlan = fetch_kline("sh600854", "chunlan_600854_unadj.csv", fq="")  # Shenwan L1 match (-3.2%)
    rongtai = fetch_kline("sh603579", "rongtai_603579_unadj.csv", fq="")  # Shenwan L1 match (-27.1%)

    # Enrich with windows & market-adjusted price
    ld = add_windows_and_market_adj(langdi_unadj, sse)
    ld_qfq = add_windows_and_market_adj(langdi_qfq, sse)
    jh = add_windows_and_market_adj(jinhai, sse)
    cl = add_windows_and_market_adj(chunlan, sse)
    rt = add_windows_and_market_adj(rongtai, sse)

    # Save enriched datasets (study window only)
    for name, df in [("langdi", ld), ("jinhai", jh), ("chunlan", cl), ("rongtai", rt)]:
        df[df["window"] != "outside"].to_csv(DATA_DIR / f"{name}_study_window.csv", index=False)

    print("=== WINDOW DATE BOUNDARIES ===")
    for w in ["pre", "accumulation", "markup", "distribution", "post"]:
        sub = ld[ld["window"] == w]
        print(f"  {w:12s}: {sub['date'].iloc[0].strftime('%Y-%m-%d')} to {sub['date'].iloc[-1].strftime('%Y-%m-%d')} ({len(sub)} trading days)")

    # ---------------------------------------------------------
    # VULNERABILITY 1: Data pipeline & adjustment consistency
    # ---------------------------------------------------------
    print("\n=== TEST 1: DATA PIPELINE & ADJUSTMENT CONSISTENCY ===")
    yf_df = yf.Ticker("603726.SS").history(start="2019-09-25", end="2020-05-15", auto_adjust=False)
    yf_df.index = yf_df.index.tz_localize(None)
    study_ld = ld[ld["window"] != "outside"].copy()
    study_qfq = ld_qfq[ld_qfq["window"] != "outside"].copy()

    # Cross-check unadjusted Eastmoney vs Yahoo Finance over study window
    merged_yf = study_ld.merge(
        yf_df[["Open", "Close", "Volume"]].reset_index().rename(columns={"Date": "date"}),
        on="date",
        how="left",
    )
    max_close_diff = (merged_yf["close"] - merged_yf["Close"]).abs().max()
    max_open_diff = (merged_yf["open"] - merged_yf["Open"]).abs().max()
    yf_missing = int(merged_yf["Close"].isna().sum())
    print(f"  Study window trading days: {len(study_ld)} (expected 20 + 104 + 20 = 144)")
    print(f"  Yahoo Finance missing dates: {yf_missing}, max |close diff|: {max_close_diff:.4f}, max |open diff|: {max_open_diff:.4f}")

    # Compare Eastmoney unadjusted vs qfq (forward-adjusted)
    pre_unadj = study_ld[study_ld["window"] == "pre"]["close"].mean()
    pre_qfq = study_qfq[study_qfq["window"] == "pre"]["close"].mean()
    print(f"  Pre-manip avg close: Unadjusted = {pre_unadj:.4f} RMB | Eastmoney qfq = {pre_qfq:.4f} RMB (diff = {pre_qfq - pre_unadj:+.4f} RMB)")
    for w in ["pre", "accumulation", "markup", "distribution", "post"]:
        a_u = study_ld[study_ld["window"] == w]["amihud_1e8"].mean()
        a_q = study_qfq[study_qfq["window"] == w]["amihud_1e8"].mean()
        r_u = study_ld[study_ld["window"] == w]["ret"].abs().mean() * 100
        r_q = study_qfq[study_qfq["window"] == w]["ret"].abs().mean() * 100
        print(f"  {w:12s}: mean|ret| unadj={r_u:.2f}% vs qfq={r_q:.2f}% | Amihud unadj={a_u:.4f} vs qfq={a_q:.4f} ({(a_q/a_u-1)*100:+.1f}%)")

    # ---------------------------------------------------------
    # STAGE METRICS: Langdi vs. Control Stocks (Jinhai, Chunlan, Rongtai, L1-3-stock median)
    # ---------------------------------------------------------
    print("\n=== STAGE SUMMARY TABLE (UNADJUSTED, NO SPLITS/DIVS IN WINDOW) ===")
    stocks = {"Langdi (603726)": ld, "Jinhai L2 (603311)": jh, "Chunlan L1 (600854)": cl, "Rongtai L1 (603579)": rt}
    stage_results = {}
    for label, df in stocks.items():
        stage_results[label] = {}
        print(f"\n--- {label} ---")
        for w in ["pre", "accumulation", "markup", "distribution", "post"]:
            ex_dates = CSRC_META["dated_wash_trade"] if label.startswith("Langdi") else None
            s = summarize_stage(df, w, exclude_dates=ex_dates, exclude_limits=True)
            stage_results[label][w] = s
            print(
                f"  {w:12s} (n={s['n_days']:2d}, lim={s['n_limit_days']:2d} [+{s['n_limit_up']}/-{s['n_limit_down']}]): "
                f"mktAdj mean={s['mkt_adj_mean']:6.2f} end={s['mkt_adj_end']:6.2f} | "
                f"turn mean={s['turnover_mean']:5.2f}% med={s['turnover_median']:5.2f}% | "
                f"Amihud mean={s['amihud_mean']:.4f} med={s['amihud_median']:.4f} | "
                f"noLim mean={s['amihud_mean_filt']:.4f} med={s['amihud_median_filt']:.4f}"
            )

    # Check Langdi limit-up and limit-down days in detail
    print("\n=== LANGDI ALL PRICE-LIMIT DAYS IN STUDY WINDOW ===")
    lim_days = study_ld[study_ld["is_limit_day"]]
    for _, r in lim_days.iterrows():
        print(
            f"  {r['date'].strftime('%Y-%m-%d')} [{r['window']:12s}]: close={r['close']:.2f}, "
            f"pct={r['pct_change_em']:+.2f}%, turn={r['turnover_pct']:.2f}%, "
            f"val={r['trading_value']/1e6:.2f}M, Amihud={r['amihud_1e8']:.4f}"
        )

    # Check Feb 3 - Feb 14 (all 10 markup days) in detail
    print("\n=== LANGDI MARKUP STAGE (2020-02-03 to 2020-02-14) DAY BY DAY ===")
    for _, r in ld[ld["window"] == "markup"].iterrows():
        print(
            f"  {r['date'].strftime('%Y-%m-%d')}: open={r['open']:.2f} close={r['close']:.2f} "
            f"pct={r['pct_change_em']:+.2f}% idx_ret={r['idx_ret']*100:+.2f}% "
            f"mktAdj={r['mkt_adj_price']:.2f} turn={r['turnover_pct']:.2f}% "
            f"val={r['trading_value']/1e6:.2f}M Amihud={r['amihud_1e8']:.4f}"
        )

    # ---------------------------------------------------------
    # TEST 5.3: LIMIT-UP SUPPORT (2020-02-12)
    # ---------------------------------------------------------
    print("\n=== TEST 5.3: LIMIT-UP SUPPORT (DATED: 2020-02-12) ===")
    for label, df in stocks.items():
        pos = df.index[df["date"] == pd.Timestamp("2020-02-12")][0]
        base5 = df.iloc[pos - 5 : pos]
        d0 = df.iloc[pos]
        d1 = df.iloc[pos + 1]
        base_lim = int(base5["is_limit_day"].sum())
        open_gap_d1 = (d1["open"] / d0["close"] - 1) * 100
        print(f"  {label}:")
        print(f"    5-day base ({base5['date'].iloc[0].strftime('%Y-%m-%d')}..{base5['date'].iloc[-1].strftime('%Y-%m-%d')}, lim_days={base_lim}): "
              f"turn_mean={base5['turnover_pct'].mean():.2f}%, Amihud_mean={base5['amihud_1e8'].mean():.4f}, Amihud_med={base5['amihud_1e8'].median():.4f}")
        print(f"    Day 0 (2020-02-12): close={d0['close']:.2f} ({d0['pct_change_em']:+.2f}%), turn={d0['turnover_pct']:.2f}%, Amihud={d0['amihud_1e8']:.4f}")
        print(f"    Day+1 (2020-02-13): open={d1['open']:.2f} (gap {open_gap_d1:+.2f}%), close={d1['close']:.2f} ({d1['pct_change_em']:+.2f}%), turn={d1['turnover_pct']:.2f}%, Amihud={d1['amihud_1e8']:.4f}")

    # ---------------------------------------------------------
    # TEST 5.4: FALSE DECLARATIONS (4 DATED DAYS)
    # ---------------------------------------------------------
    print("\n=== TEST 5.4: FALSE DECLARATIONS (4 DATED DAYS) ===")
    for item in CSRC_META["dated_false_decl"]:
        dt_str = item["date"]
        dt = pd.Timestamp(dt_str)
        pos = ld.index[ld["date"] == dt][0]
        d0 = ld.iloc[pos]
        prev = ld.iloc[pos - 1]
        base5 = ld.iloc[pos - 5 : pos]
        base5_dates = set(base5["date"].dt.strftime("%Y-%m-%d"))
        overlap_fd = base5_dates.intersection({x["date"] for x in CSRC_META["dated_false_decl"]})
        overlap_lim = int(base5["is_limit_day"].sum())
        implied_sell = item["sell_amt_rmb"] / item["sell_shares"]
        print(f"\n  Date {dt_str} [Stage: {item['stage']}] | 5d baseline overlap: false_decl={sorted(overlap_fd)}, limit_days={overlap_lim}")
        print(f"    Langdi prev_close={prev['close']:.2f} | open={d0['open']:.2f} ({(d0['open']/prev['close']-1)*100:+.2f}%) | close={d0['close']:.2f} | "
              f"ret={d0['ret']*100:+.2f}% vs SSE={d0['idx_ret']*100:+.2f}% (excess={(d0['ret']-d0['idx_ret'])*100:+.2f}pp)")
        print(f"    Langdi CSRC implied sell price={implied_sell:.2f} RMB (note: high={d0['high']:.2f}, low={d0['low']:.2f})")
        print(f"    Langdi turn: base5={base5['turnover_pct'].mean():.2f}% -> day0={d0['turnover_pct']:.2f}% ({d0['turnover_pct']-base5['turnover_pct'].mean():+.2f}pp)")
        print(f"    Langdi Amihud: base5 mean={base5['amihud_1e8'].mean():.4f} med={base5['amihud_1e8'].median():.4f} -> day0={d0['amihud_1e8']:.4f}")
        for cname, cdf in [("Jinhai", jh), ("Chunlan", cl)]:
            cpos = cdf.index[cdf["date"] == dt][0]
            cd0 = cdf.iloc[cpos]
            cbase5 = cdf.iloc[cpos - 5 : cpos]
            print(f"    {cname:7s}: ret={cd0['ret']*100:+.2f}% (excess={(cd0['ret']-cd0['idx_ret'])*100:+.2f}pp), "
                  f"turn {cbase5['turnover_pct'].mean():.2f}%->{cd0['turnover_pct']:.2f}%, "
                  f"Amihud mean {cbase5['amihud_1e8'].mean():.4f}->{cd0['amihud_1e8']:.4f}")

    # ---------------------------------------------------------
    # TEST STEP 6: SELLING PRICE COMPARISON
    # ---------------------------------------------------------
    print("\n=== TEST STEP 6: SELLING PRICE COMPARISON ===")
    gross_buy = CSRC_META["total_buy_amt"] / CSRC_META["total_buy_shares"]
    gross_sell = CSRC_META["total_sell_amt"] / CSRC_META["total_sell_shares"]
    pre_mean_unadj = ld[ld["window"] == "pre"]["close"].mean()
    pre_mean_qfq = ld_qfq[ld_qfq["window"] == "pre"]["close"].mean()
    dist_vwap = ld[ld["window"] == "distribution"]["trading_value"].sum() / ld[ld["window"] == "distribution"]["volume_shares"].sum()
    dist_mean_close = ld[ld["window"] == "distribution"]["close"].mean()
    implied_profit = CSRC_META["total_sell_amt"] - CSRC_META["total_buy_amt"]
    print(f"  Pre-manipulation avg close (unadjusted): {pre_mean_unadj:.4f} RMB")
    print(f"  Pre-manipulation avg close (Eastmoney qfq): {pre_mean_qfq:.4f} RMB  <-- DISTORTED by 2020-2025 dividends!")
    print(f"  CSRC Gross avg buying price:  {gross_buy:.4f} RMB")
    print(f"  CSRC Gross avg selling price: {gross_sell:.4f} RMB")
    print(f"  Gross sell vs pre-manip (unadj): {(gross_sell/pre_mean_unadj - 1)*100:+.2f}% ({gross_sell - pre_mean_unadj:+.4f} RMB)")
    print(f"  Gross sell vs pre-manip (qfq, wrong): {(gross_sell/pre_mean_qfq - 1)*100:+.2f}% ({gross_sell - pre_mean_qfq:+.4f} RMB)")
    print(f"  Gross sell vs gross buy: {(gross_sell/gross_buy - 1)*100:+.2f}% ({gross_sell - gross_buy:+.4f} RMB)")
    print(f"  Market distribution mean close = {dist_mean_close:.4f} RMB, distribution VWAP = {dist_vwap:.4f} RMB")
    print(f"  Sell - Buy gross spread = RMB {implied_profit:,.2f} vs CSRC illegal gains = RMB {CSRC_META['illegal_gains']:,.2f} (diff = RMB {implied_profit - CSRC_META['illegal_gains']:,.2f}, commissions/stamp duty)")

    # Save structured summary JSON
    summary = {
        "stage_results": stage_results,
        "step6": {
            "pre_mean_unadj": pre_mean_unadj,
            "pre_mean_qfq": pre_mean_qfq,
            "gross_buy": gross_buy,
            "gross_sell": gross_sell,
            "dist_mean_close": dist_mean_close,
            "dist_vwap": dist_vwap,
            "gross_spread_rmb": implied_profit,
            "csrc_illegal_gains_rmb": CSRC_META["illegal_gains"],
        },
    }
    (OUT_DIR / "pilot_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSaved data to data/ and outputs/pilot_summary.json")


if __name__ == "__main__":
    main()
