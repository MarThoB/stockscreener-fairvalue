from stockdex import Ticker as SDTicker
import yfinance as yf
import pandas as pd
import numpy as np

# ==============================
# Einstellungen
# ==============================
SYMBOLS = [
    "ABNB","ADBE","ADSK","AMD","AMZN","ANET","APPF","ARM","ASML","AXON",
    "BABA","BKNG","CDNS","CRWD","CRM","CVLT","DSGX","DT","EDU","ESTC",
    "EW","FTNT","GMAB","GOOG","GRAB","HIMS","ISRG","JNJ","KLAC","KSPI",
    "LLY","LRCX","MDB","MELI","MNDY","MRVL","MSFT","NOW","NTSK","NU",
    "NVDA","NVO","PANW","PODD","SE","SNPS","SOFI","SPGI","S","SYK",
    "TSM","TTD","TXN","VRTX",
    "RMBS","11B.WA","1211.HK","3994.T","TCEHY","1810.HK","CAMX.ST",
    "6857.T","NEM.DE","8035.T","AFX.DE",
]

HALFLIFE = "730D"
FILL_BEFORE_FIRST = False


# =============================================================================
# Helper: Company Name
# =============================================================================
def get_company_name(symbol: str) -> str:
    """
    Holt den Company-Namen über yfinance.
    Fällt bei Problemen auf das Symbol zurück.
    """
    try:
        t = yf.Ticker(symbol)
        get_info = getattr(t, "get_info", None)
        info = get_info() if callable(get_info) else getattr(t, "info", {}) or {}
        name = info.get("shortName") or info.get("longName") or info.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    except Exception:
        pass
    return symbol


# =============================================================================
# Helper: Abstand zum All Time High
# =============================================================================
def get_dist_to_ath(symbol: str) -> float:
    """
    Liefert den prozentuellen Abstand zum All-Time-High (ATH) auf Basis
    des Adjusted Close:

        dist_to_ath_% = (1 - current / ath) * 100

    =>  0%  = am ATH
        >0% = unter ATH
        <0% = über dem bisherigen ATH (neues Hoch)
    """
    try:
        px = yf.download(symbol, period="max", interval="1d",
                         auto_adjust=True, progress=False)
        if px.empty:
            return np.nan

        close = px["Close"]

        # Falls 'Close' ein DataFrame (z.B. wegen MultiIndex) ist, erste Spalte nehmen
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        close = close.dropna()
        if close.empty:
            return np.nan

        current = float(close.iloc[-1])  # jetzt wirkliche Skalar
        ath = float(close.max())

        if ath <= 0:
            return np.nan

        dist_pct = (1.0 - current / ath) * 100.0
        return dist_pct
    except Exception:
        return np.nan


# =============================================================================
# Helper für Finviz/stockdex-Logik
# =============================================================================
def fy_from_cutoff(date: pd.Timestamp, cutoff_month: int, cutoff_day: int) -> int:
    m, d = int(date.month), int(date.day)
    if (m < cutoff_month) or (m == cutoff_month and d <= cutoff_day):
        return int(date.year)
    return int(date.year) + 1


def compute_potentials_finviz(symbol: str,
                              halflife: str = HALFLIFE,
                              fill_before_first: bool = FILL_BEFORE_FIRST):
    """
    Finviz/stockdex-Logik:
    Gibt (pot_now_%, pot_1y_%) zurück, oder (nan, nan) bei Problem.
    """
    try:
        t = SDTicker(symbol)

        # Annual (FY)
        df_fy = t.finviz_earnings_annual_data()[["fiscalEndDate", "salesActual", "salesEstimate"]].copy()
        df_fy["fiscalEndDate"] = pd.to_datetime(df_fy["fiscalEndDate"])
        df_fy = df_fy.sort_values("fiscalEndDate").reset_index(drop=True)
        df_fy["fy"] = df_fy["fiscalEndDate"].dt.year

        # Quarterly
        df_q = t.finviz_earnings_data()[["fiscalPeriod", "fiscalEndDate", "salesActual", "salesEstimate"]].copy()
        df_q["fiscalEndDate"] = pd.to_datetime(df_q["fiscalEndDate"])
        df_q = df_q.sort_values("fiscalEndDate").reset_index(drop=True)
        df_q["quarter"] = pd.to_numeric(df_q["fiscalPeriod"].str.extract(r"Q(\d)")[0], errors="coerce")

        # 2) FY-Cutoff aus Annual-Actuals ableiten
        rev_hist = (
            df_fy.dropna(subset=["salesActual"])
                 .loc[:, ["fy", "fiscalEndDate", "salesActual"]]
                 .rename(columns={"salesActual": "revenue"})
                 .assign(source="actual_fy")
                 .sort_values("fy")
                 .reset_index(drop=True)
        )
        if rev_hist.empty:
            return (np.nan, np.nan)

        last_actual_fy = int(rev_hist["fy"].max())
        _last_end = rev_hist.loc[rev_hist["fy"] == last_actual_fy, "fiscalEndDate"].iloc[0]
        CUT_M, CUT_D = int(_last_end.month), int(_last_end.day)

        # Quartale dem FY zuordnen
        df_q["fy"] = df_q["fiscalEndDate"].apply(lambda d: fy_from_cutoff(pd.Timestamp(d), CUT_M, CUT_D))

        # 3) Laufendes FY: Actual-Quartale + Estimates
        current_fy = last_actual_fy + 1
        q_curr_all = df_q[df_q["fy"] == current_fy].copy()

        q_curr_all["used"] = pd.Series(index=q_curr_all.index, dtype="object")
        q_curr_all.loc[q_curr_all["salesActual"].notna(), "used"] = "actual"
        q_curr_all.loc[q_curr_all["salesActual"].isna() & q_curr_all["salesEstimate"].notna(), "used"] = "estimate"
        q_curr_all["value"] = np.where(
            q_curr_all["salesActual"].notna(),
            q_curr_all["salesActual"],
            q_curr_all["salesEstimate"],
        )

        q_curr = q_curr_all.dropna(subset=["value"]).copy()
        if not q_curr.empty and q_curr["quarter"].notna().any():
            q_curr = (
                q_curr.sort_values(["fiscalEndDate"])
                      .groupby("quarter", as_index=False)
                      .first()
            )
            q_curr = q_curr.sort_values("quarter").head(4)

        rev_current = pd.DataFrame(columns=["fy", "fiscalEndDate", "revenue", "source"])
        if not q_curr.empty:
            fy_end_date_curr = pd.Timestamp(year=current_fy, month=CUT_M, day=CUT_D)
            fy_sum = float(q_curr["value"].sum())
            rev_current = pd.DataFrame([{
                "fy": current_fy,
                "fiscalEndDate": fy_end_date_curr,
                "revenue": fy_sum,
                "source": "current_fy_mixed_q",
            }])

        # 4) Zukünftige FYs (Annual-Estimates)
        rev_future = (
            df_fy[df_fy["salesActual"].isna() & df_fy["salesEstimate"].notna()]
            .loc[:, ["fy", "fiscalEndDate", "salesEstimate"]]
            .rename(columns={"salesEstimate": "revenue"})
            .assign(source="est_fy")
            .sort_values("fy")
            .reset_index(drop=True)
        )
        rev_future = rev_future[rev_future["fy"] > current_fy].reset_index(drop=True)

        # 5) Umsatz-Stützpunkte kombinieren
        rev_points = (
            pd.concat([rev_hist, rev_current, rev_future], ignore_index=True)
              .dropna(subset=["fiscalEndDate", "revenue"])
              .drop_duplicates(subset=["fiscalEndDate"])
              .sort_values("fiscalEndDate")
              .reset_index(drop=True)
        )
        if rev_points.empty:
            return (np.nan, np.nan)

        start_date = rev_points["fiscalEndDate"].min()
        end_date = rev_points["fiscalEndDate"].max()

        # Kurse (daily) im gleichen Fenster (stockdex -> yahoo_api_price)
        px = t.yahoo_api_price(range="max", dataGranularity="1d")
        px["timestamp"] = pd.to_datetime(px["timestamp"])
        px = px.sort_values("timestamp")
        px = px[(px["timestamp"] >= start_date) & (px["timestamp"] <= end_date)].reset_index(drop=True)
        if px.empty:
            return (np.nan, np.nan)
        close = px["close"]

        # Umsatz: tägliches Raster
        full_index = pd.date_range(start=px["timestamp"].min(), end=end_date, freq="D")
        s_pts = rev_points.set_index("fiscalEndDate")["revenue"].sort_index()
        s_daily_full = (
            s_pts.reindex(s_pts.index.union(full_index))
                 .interpolate("time")
                 .reindex(full_index)
        )
        if fill_before_first:
            s_daily_full = s_daily_full.ffill()

        rev_on_px = s_daily_full.reindex(px["timestamp"], method="pad")

        # 6) K/U & Fair-K/U (EWMA)
        ratio_series = pd.Series(close.values / rev_on_px.values, index=px["timestamp"]).dropna()
        if ratio_series.empty:
            return (np.nan, np.nan)

        ratio_ewma = ratio_series.ewm(halflife=halflife, times=ratio_series.index, adjust=True).mean()
        fair_kuv_today = float(ratio_ewma.iloc[-1])

        fair_price_all = s_daily_full * fair_kuv_today

        today = ratio_series.index.max()
        rev_today_mio = float(s_daily_full.reindex([today], method="pad").iloc[0])
        fair_today = rev_today_mio * fair_kuv_today
        current_price = float(close.iloc[-1])

        fair_norm_left = fair_price_all / fair_today
        k = fair_today / current_price

        pot_now = (k - 1.0) * 100.0

        one_year_target = min(today + pd.Timedelta(days=365), fair_norm_left.index.max())
        fair_plus1y = float(fair_price_all.reindex([one_year_target], method="nearest").iloc[0])
        pot_1y = (fair_plus1y / current_price - 1.0) * 100.0

        return (pot_now, pot_1y)

    except Exception:
        return (np.nan, np.nan)


# =============================================================================
# Helper für yfinance-Logik (Fallback)
# =============================================================================
def _pick_revenue_row(df: pd.DataFrame):
    for cand in ["Total Revenue", "Operating Revenue", "Revenue"]:
        if cand in df.index:
            return cand
    return None


def get_annual_revenue_yf(t: yf.Ticker) -> pd.DataFrame:
    inc = t.income_stmt
    if inc is None or inc.empty:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])
    row = _pick_revenue_row(inc)
    if not row:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])
    s = inc.loc[row]
    df = (
        pd.DataFrame(
            {
                "fiscalEndDate": pd.to_datetime(s.index, errors="coerce"),
                "revenue": s.values.astype(float),
            }
        )
        .dropna(subset=["fiscalEndDate", "revenue"])
        .sort_values("fiscalEndDate")
        .reset_index(drop=True)
    )
    df["revenue"] = df["revenue"] / 1e6  # Mio
    df["source"] = "actual"
    return df


def get_ttm_revenue_point_yf(t: yf.Ticker) -> pd.DataFrame:
    ttm = getattr(t, "ttm_income_stmt", None)
    if ttm is not None and not ttm.empty:
        row = _pick_revenue_row(ttm)
        if row:
            col = ttm.columns[0]
            return (
                pd.DataFrame(
                    [
                        {
                            "fiscalEndDate": pd.to_datetime(col, errors="coerce"),
                            "revenue": float(ttm.loc[row, col]) / 1e6,
                            "source": "ttm",
                        }
                    ]
                ).dropna(subset=["fiscalEndDate"])
            )

    # Fallback: rollierende 4 Quartale
    q = t.quarterly_income_stmt
    if q is None or q.empty:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])
    row = _pick_revenue_row(q)
    if not row:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])
    cols = pd.to_datetime(list(q.columns), errors="coerce")
    s = pd.Series(q.loc[row].values.astype(float), index=cols).dropna().sort_index()
    last4 = s.tail(4)
    if last4.empty:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])
    return pd.DataFrame(
        [
            {
                "fiscalEndDate": last4.index.max(),
                "revenue": last4.sum() / 1e6,
                "source": "ttm",
            }
        ]
    )


def get_revenue_estimates_from_growth(t: yf.Ticker,
                                      last_fy_date: pd.Timestamp,
                                      last_fy_rev_mio: float) -> pd.DataFrame:
    est = t.revenue_estimate
    if est is None or est.empty or "growth" not in est.columns:
        return pd.DataFrame(columns=["fiscalEndDate", "revenue", "source"])

    def g(key):
        return (
            float(est.loc[key, "growth"])
            if key in est.index and pd.notna(est.loc[key, "growth"])
            else np.nan
        )

    g0, g1 = g("0y"), g("+1y")
    rows = []
    base0 = last_fy_rev_mio

    if np.isfinite(g0):
        fy0 = base0 * (1 + g0)
        rows.append(
            {
                "fiscalEndDate": (last_fy_date + pd.DateOffset(years=1)).normalize(),
                "revenue": fy0,
                "source": "est",
            }
        )
        base1 = fy0
    else:
        base1 = np.nan

    if np.isfinite(g1) and np.isfinite(base1):
        fy1 = base1 * (1 + g1)
        rows.append(
            {
                "fiscalEndDate": (last_fy_date + pd.DateOffset(years=2)).normalize(),
                "revenue": fy1,
                "source": "est",
            }
        )
    return pd.DataFrame(rows)


def compute_potentials_yfinance(symbol: str,
                                halflife: str = HALFLIFE,
                                fill_before_first: bool = FILL_BEFORE_FIRST):
    """
    yfinance-Logik (Fallback):
    Gibt (pot_now_%, pot_1y_%) zurück, oder (nan, nan) bei Problem.
    """
    try:
        t = yf.Ticker(symbol)

        rev_hist = get_annual_revenue_yf(t)
        if rev_hist.empty:
            return (np.nan, np.nan)

        ttm_pt = get_ttm_revenue_point_yf(t)

        last_fy_date = rev_hist["fiscalEndDate"].max()
        last_fy_rev = float(rev_hist.loc[rev_hist["fiscalEndDate"].idxmax(), "revenue"])

        rev_future = get_revenue_estimates_from_growth(t, last_fy_date, last_fy_rev)

        rev_points = (
            pd.concat([rev_hist, ttm_pt, rev_future], ignore_index=True)
            .dropna(subset=["fiscalEndDate", "revenue"])
            .drop_duplicates(subset=["fiscalEndDate"])
            .sort_values("fiscalEndDate")
            .reset_index(drop=True)
        )
        if rev_points.empty:
            return (np.nan, np.nan)

        start_date = rev_points["fiscalEndDate"].min()
        end_date = rev_points["fiscalEndDate"].max()

        px = yf.download(
            symbol,
            start=start_date.date(),
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if px.empty:
            return (np.nan, np.nan)

        if isinstance(px.columns, pd.MultiIndex):
            px.columns = [c[0] for c in px.columns]
        px = (
            px.reset_index()
              .rename(columns={"Date": "timestamp"})
              .assign(timestamp=lambda d: pd.to_datetime(d["timestamp"]))
              .sort_values("timestamp")
              .reset_index(drop=True)
        )
        close = px["Close"]

        full_index = pd.date_range(start=px["timestamp"].min(), end=end_date, freq="D")
        s_pts = rev_points.set_index("fiscalEndDate")["revenue"].sort_index()
        s_daily_full = (
            s_pts.reindex(s_pts.index.union(full_index))
                 .interpolate("time")
                 .reindex(full_index)
        )
        if fill_before_first:
            s_daily_full = s_daily_full.ffill()

        rev_on_px = s_daily_full.reindex(px["timestamp"], method="pad")

        ratio_series = pd.Series(close.values / rev_on_px.values, index=px["timestamp"]).dropna()
        if ratio_series.empty:
            return (np.nan, np.nan)

        today = ratio_series.index.max()
        current_price = float(close.iloc[-1])

        ratio_ewma = ratio_series.ewm(halflife=halflife, times=ratio_series.index, adjust=True).mean()
        fair_kuv_today = float(ratio_ewma.loc[today])

        fair_price_all = s_daily_full * fair_kuv_today
        rev_today_mio = float(s_daily_full.reindex([today], method="pad").iloc[0])
        fair_today = rev_today_mio * fair_kuv_today

        fair_norm_left = fair_price_all / fair_today

        k = fair_today / current_price
        pot_now = (k - 1) * 100

        if not rev_future.empty:
            one_year_date = rev_future["fiscalEndDate"].max()
        else:
            future_idx = fair_norm_left.index[fair_norm_left.index > today]
            one_year_date = future_idx.max() if len(future_idx) > 0 else today

        fair_plus1y = float(fair_price_all.reindex([one_year_date], method="nearest").iloc[0])
        pot_1y = (fair_plus1y / current_price - 1) * 100

        return (pot_now, pot_1y)

    except Exception:
        return (np.nan, np.nan)


# =============================================================================
# Wrapper: primär Finviz, sonst yfinance
# =============================================================================
def compute_potentials_with_fallback(symbol: str):
    pot_now_fz, pot_1y_fz = compute_potentials_finviz(symbol)
    if np.isfinite(pot_1y_fz):   # Finviz liefert etwas Sinnvolles
        return pot_now_fz, pot_1y_fz, "finviz"

    # Fallback: yfinance
    pot_now_yf, pot_1y_yf = compute_potentials_yfinance(symbol)
    source = "yfinance" if np.isfinite(pot_1y_yf) else "none"
    return pot_now_yf, pot_1y_yf, source


# =============================================================================
# Haupt-Loop
# =============================================================================

def main():
    rows = []
    for sym in SYMBOLS:
        print(f"Bearbeite: {sym} ...")
        pot_now, pot_1y, src = compute_potentials_with_fallback(sym)
        name = get_company_name(sym)
        dist_ath = get_dist_to_ath(sym)

        rows.append(
            {
                "symbol": sym,
                "name": name,
                "source": src,
                "pot_now_%": pot_now,
                "pot_1y_%": pot_1y,
                "dist_to_ath_%": dist_ath,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("pot_1y_%", ascending=False)

    # ---------- hübscher formatieren ----------
    # Namen aufräumen und kürzen
    df["name"] = (
        df["name"]
        .str.replace(r"\s+I$", "", regex=True)   # dieses einzelne " I" am Ende entfernen
        .str.slice(0, 28)                       # max. 28 Zeichen
    )

    # Werte runden
    df["pot_now_%"] = df["pot_now_%"].round(1)
    df["pot_1y_%"] = df["pot_1y_%"].round(1)
    df["dist_to_ath_%"] = df["dist_to_ath_%"].round(1)

    # Spaltenreihenfolge & Anzeige
    df_print = df[["symbol", "name", "source", "pot_now_%", "pot_1y_%", "dist_to_ath_%"]]

    pd.set_option("display.float_format", lambda x: f"{x:6.1f}")

    print("\n============================")
    print("Ranking nach 1Y-Potential (absteigend) mit Fallback")
    print("============================\n")
    print(df_print.to_string(index=False, justify="left"))

def run_screener() -> pd.DataFrame:
    """
    Führt den Screener aus und gibt einen DataFrame zurück.
    (Keine Prints, nur Daten.)
    """
    rows = []
    for sym in SYMBOLS:
        print(f"Bearbeite: {sym} ...")
        pot_now, pot_1y, src = compute_potentials_with_fallback(sym)
        name = get_company_name(sym)
        dist_ath = get_dist_to_ath(sym)

        rows.append(
            {
                "symbol": sym,
                "name": name,
                "source": src,
                "pot_now_%": pot_now,
                "pot_1y_%": pot_1y,
                "dist_to_ath_%": dist_ath,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("pot_1y_%", ascending=False)

    # ---------- hübscher formatieren ----------
    df["name"] = (
        df["name"]
        .str.replace(r"\s+I$", "", regex=True)
        .str.slice(0, 28)
    )

    df["pot_now_%"] = df["pot_now_%"].round(1)
    df["pot_1y_%"] = df["pot_1y_%"].round(1)
    df["dist_to_ath_%"] = df["dist_to_ath_%"].round(1)

    # Diese Spaltenreihenfolge verwenden wir in der App
    df = df[["symbol", "name", "source", "pot_now_%", "pot_1y_%", "dist_to_ath_%"]]

    return df


# Optional: weiterhin als Konsolen-Skript nutzbar
if __name__ == "__main__":
    df = run_screener()
    pd.set_option("display.float_format", lambda x: f"{x:6.1f}")
    print("\n============================")
    print("Ranking nach 1Y-Potential (absteigend) mit Fallback")
    print("============================\n")
    print(df.to_string(index=False, justify="left"))
