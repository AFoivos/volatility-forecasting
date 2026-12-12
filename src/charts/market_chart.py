"""Interactive market charts with Plotly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass(frozen=True)
class MarketChart:
    """Candlestick or line chart with optional panels below it."""

    timestamp_column: str = "timestamp"
    main_chart: tuple[str, ...] = ("open", "high", "low", "close")
    panels: tuple[tuple[str, ...], ...] = ()
    main_chart_type: Literal["candlestick", "line"] = "candlestick"
    height: int = 900
    show_range_slider: bool = False
    main_chart_height_ratio: float = 0.60

    def build(self, df: pd.DataFrame) -> go.Figure:
        """Return the Plotly figure."""
        self._validate_input(df)
        total_rows = 1 + len(self.panels)
        row_heights = self._calculate_row_heights()
        figure = make_subplots(
            rows=total_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=row_heights,
        )

        if self.main_chart_type == "candlestick":
            self._add_candlestick_main_chart(figure=figure, df=df)
        else:
            self._add_line_main_chart(figure=figure, df=df)

        for row_number, panel_columns in enumerate(self.panels, start=2):
            self._add_panel(figure=figure, df=df, row_number=row_number, columns=panel_columns)

        figure.update_layout(
            height=self.height,
            hovermode="x unified",
            template="plotly_dark",
            margin=dict(l=50, r=30, t=40, b=40),
        )

        figure.update_xaxes(rangeslider_visible=self.show_range_slider, row=1, col=1)

        return figure

    def show(self, df: pd.DataFrame) -> None:
        """Build the figure and display it."""
        figure = self.build(df)
        figure.show()

    def _validate_input(self, df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__!r}.")

        if not self.main_chart:
            raise ValueError("main_chart must contain at least one column.")

        for panel_index, panel_columns in enumerate(self.panels, start=1):
            if not panel_columns:
                raise ValueError(f"Panel {panel_index} contains no columns.")

        if self.panels:
            if not 0 < self.main_chart_height_ratio < 1:
                raise ValueError(
                    "main_chart_height_ratio must be between 0 and 1 when panels are present."
                )

        required_columns = {self.timestamp_column, *self.main_chart}

        for panel_columns in self.panels:
            required_columns.update(panel_columns)

        available_columns = set(df.columns)
        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                "Chart requires columns that are missing "
                f"from the DataFrame: {sorted(missing_columns)}"
            )

        if self.main_chart_type == "candlestick":
            required_ohlc = {"open", "high", "low", "close"}
            main_columns = set(self.main_chart)
            missing_ohlc = required_ohlc - main_columns

            if missing_ohlc:
                raise ValueError(
                    "Candlestick main chart requires "
                    "open/high/low/close in main_chart. "
                    f"Missing: {sorted(missing_ohlc)}"
                )

    def _calculate_row_heights(self) -> list[float]:
        if not self.panels:
            return [1.0]

        remaining_height = 1.0 - self.main_chart_height_ratio
        panel_height = remaining_height / len(self.panels)

        return [self.main_chart_height_ratio, *[panel_height for _ in self.panels]]

    def _add_candlestick_main_chart(self, figure: go.Figure, df: pd.DataFrame) -> None:
        figure.add_trace(
            go.Candlestick(
                x=df[self.timestamp_column],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["close"],
                name="OHLC",
            ),
            row=1,
            col=1,
        )

        ohlc_columns = {"open", "high", "low", "close"}
        overlay_columns = [column for column in self.main_chart if column not in ohlc_columns]

        for column in overlay_columns:
            figure.add_trace(
                go.Scatter(x=df[self.timestamp_column], y=df[column], mode="lines", name=column),
                row=1,
                col=1,
            )

    def _add_line_main_chart(self, figure: go.Figure, df: pd.DataFrame) -> None:
        for column in self.main_chart:
            figure.add_trace(
                go.Scatter(x=df[self.timestamp_column], y=df[column], mode="lines", name=column),
                row=1,
                col=1,
            )

    def _add_panel(
        self, figure: go.Figure, df: pd.DataFrame, row_number: int, columns: tuple[str, ...]
    ) -> None:
        for column in columns:
            figure.add_trace(
                go.Scatter(x=df[self.timestamp_column], y=df[column], mode="lines", name=column),
                row=row_number,
                col=1,
            )


__all__ = ["MarketChart"]
