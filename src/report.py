from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.detectors import active_signals_on_bar

console = Console()

PATTERN_LABELS = {
    "golden_cross_20_50": "Golden Cross (20/50)",
    "death_cross_20_50": "Death Cross (20/50)",
    "bb_squeeze": "BB Squeeze (Low Vol)",
    "breakout_high_20d": "20d Breakout + Vol",
    "breakdown_low_20d": "20d Breakdown + Vol",
    "oversold_bounce_setup": "Oversold Bounce",
    "overbought_fade_setup": "Overbought Fade",
}


def _fmt_pct(val: object, show_sign: bool = True) -> str:
    if pd.isna(val):
        return "-"
    num = float(val)
    if show_sign:
        color = "green" if num > 0 else "red" if num < 0 else "white"
        return f"[{color}]{num:+.1f}%[/{color}]"
    return f"{num:.0f}%"


def _build_verdict(df: pd.DataFrame, study: pd.DataFrame) -> str:
    latest = df.iloc[-1]
    rsi = float(latest["rsi_14"])
    z = float(latest["z_score_20d"])
    vol_z = float(latest["vol_z_20d"])

    momentum = "oversold" if rsi < 35 else "overbought" if rsi > 65 else "neutral"
    volume = "very quiet" if vol_z < -1.0 else "elevated" if vol_z > 1.0 else "normal"
    active = [PATTERN_LABELS.get(p, p) for p in active_signals_on_bar(df, -1)]
    sig_txt = ", ".join(active) if active else "no fresh signals today"

    best_txt = ""
    if not study.empty and "mean_20d_pct" in study.columns:
        valid = study[study["events"] >= 3].dropna(subset=["mean_20d_pct"])
        if not valid.empty:
            best = valid.sort_values("mean_20d_pct", ascending=False).iloc[0]
            best_name = PATTERN_LABELS.get(best["pattern"], best["pattern"])
            best_txt = (
                f" | Best 20d avg (n>={int(best['events'])}): "
                f"{best_name} ({float(best['mean_20d_pct']):+.1f}%)"
            )

    return f"Momentum is {momentum} (Z={z:+.2f}), volume is {volume}, {sig_txt}{best_txt}."


def print_ticker_report(ticker: str, df: pd.DataFrame, event_study: pd.DataFrame) -> None:
    if df.empty:
        console.print(f"[yellow]{ticker}: no data[/yellow]")
        return

    latest = df.iloc[-1]
    latest_date = df.index[-1].strftime("%Y-%m-%d")

    header = (
        f"[bold]{ticker}[/bold] ({latest_date})  •  "
        f"Close [bold]{latest['close']:.2f}[/bold]  •  "
        f"RSI {latest['rsi_14']:.1f}  •  "
        f"Z20 {latest['z_score_20d']:+.2f}  •  "
        f"VolZ {latest['vol_z_20d']:+.2f}\n"
        f"[dim]{_build_verdict(df, event_study)}[/dim]"
    )
    console.print(Panel(header, expand=False))

    if event_study.empty:
        return

    table = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    table.add_column("Pattern", no_wrap=True)
    table.add_column("N", justify="right")
    table.add_column("5d Avg", justify="right")
    table.add_column("5d Win", justify="right")
    table.add_column("10d Avg", justify="right")
    table.add_column("20d Avg", justify="right")
    table.add_column("20d Win", justify="right")
    table.add_column("Note", style="dim")

    for _, row in event_study.iterrows():
        n = int(row["events"])
        note = "small n" if n < 10 else ("ok" if n >= 30 else "low n")
        table.add_row(
            PATTERN_LABELS.get(row["pattern"], str(row["pattern"])),
            str(n),
            _fmt_pct(row.get("mean_5d_pct")),
            _fmt_pct(row.get("win_5d_pct"), show_sign=False),
            _fmt_pct(row.get("mean_10d_pct")),
            _fmt_pct(row.get("mean_20d_pct")),
            _fmt_pct(row.get("win_20d_pct"), show_sign=False),
            note,
        )

    console.print(table)
    console.print()
