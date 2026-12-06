"""
Matplotlib chart helpers for the chatbot.

Each function returns a base64-encoded PNG string so the chat can store and show
the picture without writing files:   st.image(base64.b64decode(png_string))
"""

import base64
import io

import matplotlib

matplotlib.use("Agg")  # no pop-up windows; draw into memory
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402

# Palette shared with the Streamlit UI
BG = "#0F1B2D"
PANEL = "#14243B"
TEXT = "#E6EDF7"
MUTED = "#8FA3BF"
TEAL = "#2DD4BF"
AMBER = "#F59E0B"
PURPLE = "#A78BFA"
GRID = "#1F3350"
SERIES_COLORS = [TEAL, AMBER, PURPLE, "#F472B6", "#60A5FA"]


def _figure(figsize=(8, 3.6)):
    fig, ax = plt.subplots(figsize=figsize, dpi=130)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    return fig, ax


def _to_base64(fig):
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _style_legend(ax):
    legend = ax.legend(facecolor=PANEL, edgecolor=GRID, fontsize=8, loc="upper left")
    for text in legend.get_texts():
        text.set_color(TEXT)


def prediction_chart_base64(history, forecast, ticker, history_days=30):
    """History (last 30 days) + forecast line with an uncertainty band."""
    fig, ax = _figure()
    hist = history.tail(history_days)
    ax.plot(hist["date"], hist["close"], color=TEAL, linewidth=2, label="Actual close")
    # Connect the last actual point to the first forecast point
    xs = [hist["date"].iloc[-1]] + list(forecast["Date"])
    ys = [hist["close"].iloc[-1]] + list(forecast["Predicted_Close"])
    ax.plot(xs, ys, color=AMBER, linewidth=2, linestyle="--", marker="o", markersize=4,
            label="Forecast")
    ax.fill_between(forecast["Date"], forecast["Lower"], forecast["Upper"], color=AMBER,
                    alpha=0.15, label="Typical error range")
    ax.axvline(hist["date"].iloc[-1], color=MUTED, linewidth=0.8, linestyle=":")
    ax.set_title(f"{ticker}: last {len(hist)} days and {len(forecast)}-day forecast",
                 color=TEXT, fontsize=11, loc="left")
    ax.set_ylabel("Price (USD)", color=MUTED, fontsize=8)
    _style_legend(ax)
    return _to_base64(fig)


def price_chart_base64(df, ticker, days=90):
    """Close price with the 7/30/90 day moving averages."""
    fig, ax = _figure()
    d = df.tail(days)
    ax.plot(d["date"], d["close"], color=TEAL, linewidth=2, label="Close")
    ax.plot(d["date"], d["ma_7"], color=AMBER, linewidth=1.2, label="MA 7")
    ax.plot(d["date"], d["ma_30"], color=PURPLE, linewidth=1.2, label="MA 30")
    ax.plot(d["date"], d["ma_90"], color="#F472B6", linewidth=1.2, label="MA 90")
    ax.set_title(f"{ticker}: price and moving averages (last {len(d)} days)",
                 color=TEXT, fontsize=11, loc="left")
    ax.set_ylabel("Price (USD)", color=MUTED, fontsize=8)
    _style_legend(ax)
    return _to_base64(fig)


def compare_chart_base64(frames, days=180):
    """Several stocks rebased to 100 at the start so they can be compared fairly."""
    fig, ax = _figure()
    for i, (ticker, df) in enumerate(frames.items()):
        d = df.tail(days)
        ax.plot(d["date"], d["close"] / d["close"].iloc[0] * 100, linewidth=2,
                color=SERIES_COLORS[i % len(SERIES_COLORS)], label=ticker)
    ax.set_title(f"Performance, rebased to 100 (last {days} days)", color=TEXT, fontsize=11,
                 loc="left")
    ax.set_ylabel("Index (start = 100)", color=MUTED, fontsize=8)
    _style_legend(ax)
    return _to_base64(fig)
