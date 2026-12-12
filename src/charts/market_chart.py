"""
Εργαλεία διαδραστικών γραφημάτων αγοράς.

Το module αυτό περιέχει τον MarketChart, ο οποίος είναι
υπεύθυνος για την οπτικοποίηση market time-series datasets
μέσα σε notebooks.

Στόχος
------
Να παρέχει ένα reusable interactive charting component
με λογική παρόμοια με trading platforms όπως:

- TradingView
- cTrader
- MetaTrader

χωρίς όμως να επιχειρεί να υλοποιήσει ολόκληρο
charting terminal.

Η βασική αρχιτεκτονική είναι:

DataFrame
    ↓
MarketChart configuration
    ↓
main chart
    ├── candlestick ή line representation
    └── optional overlay columns
    ↓
0..N dynamic panels
    ├── panel 1 -> one or more columns
    ├── panel 2 -> one or more columns
    └── ...
    ↓
interactive Plotly figure


Διαχωρισμός ευθυνών
----------------------
Το module αυτό αναλαμβάνει μόνο visualization.

Δεν αναλαμβάνει:

- data loading,
- data validation,
- data cleaning,
- feature calculation,
- strategy logic,
- backtesting,
- experiment configuration.

Το DataFrame θεωρείται ήδη prepared από τα προηγούμενα
layers του project.


Notebook-oriented design
------------------------
Το chart configuration περνά απευθείας ως parameters
της MarketChart class.

Αυτό είναι σκόπιμο.

Στην exploratory research φάση θέλουμε να μπορούμε
να αλλάζουμε γρήγορα:

- main-chart columns,
- overlays,
- panels,
- panel columns,

απευθείας μέσα σε notebook cells χωρίς να τροποποιούμε
external YAML configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


@dataclass(frozen=True)
class MarketChart:
    """
    Δημιουργεί interactive market chart με δυναμικά panels.

    Παράμετροι
    ----------
    timestamp_column : str
        Η column που χρησιμοποιείται ως κοινός χρονικός άξονας.

        Default:
        "timestamp"

    main_chart : tuple[str, ...]
        Columns που θέλουμε να εμφανίζονται στο main chart.

        Για:

            main_chart_type="candlestick"

        αναμένουμε τουλάχιστον τις canonical OHLC columns:

            "open"
            "high"
            "low"
            "close"

        Επιπλέον columns μπορούν να προστεθούν στο ίδιο tuple
        και θα εμφανιστούν ως line overlays πάνω από τα candles.

        Παράδειγμα:

            (
                "open",
                "high",
                "low",
                "close",
                "sma_20",
                "sma_50",
            )

        Για:

            main_chart_type="line"

        όλες οι columns σχεδιάζονται ως ανεξάρτητες lines.

    panels : tuple[tuple[str, ...], ...]
        Dynamic collection από secondary panels.

        Κάθε εσωτερικό tuple αντιπροσωπεύει ένα panel.

        Παράδειγμα:

            (
                (
                    "simple_return",
                    "log_return",
                ),
                (
                    "volatility_20",
                ),
            )

        σημαίνει:

            Panel 1
                simple_return
                log_return

            Panel 2
                volatility_20

        Δεν υπάρχει hard-coded όριο στον αριθμό των panels.

    main_chart_type : {"candlestick", "line"}
        Ο τρόπος εμφάνισης του main chart.

        Default:
        "candlestick"

    height : int
        Συνολικό ύψος του Plotly figure σε pixels.

        Default:
        900

    show_range_slider : bool
        Καθορίζει αν θα εμφανίζεται ο Plotly range slider
        κάτω από το chart.

        Default:
        False

    main_chart_height_ratio : float
        Ποσοστό του συνολικού vertical plotting space
        που δεσμεύεται από το main chart όταν υπάρχουν panels.

        Για παράδειγμα:

            0.60

        σημαίνει ότι το main chart παίρνει περίπου το 60%
        του διαθέσιμου vertical χώρου και το υπόλοιπο
        κατανέμεται ισόποσα στα secondary panels.

        Default:
        0.60

    Σημειώσεις
    -----
    Η class δεν μεταβάλλει το input DataFrame.

    Το Plotly figure δημιουργείται από τα υπάρχοντα δεδομένα
    και επιστρέφεται στον caller.

    Αυτό μας επιτρέπει είτε:

        chart.show(df)

    είτε:

        fig = chart.build(df)

    ώστε αργότερα να μπορούμε να κάνουμε additional
    notebook-specific customization πάνω στο figure.
    """

    # -----------------------------------------------------------------
    # Ρύθμιση δεδομένων
    # -----------------------------------------------------------------

    timestamp_column: str = "timestamp"

    main_chart: tuple[str, ...] = (
        "open",
        "high",
        "low",
        "close",
    )

    panels: tuple[
        tuple[str, ...],
        ...
    ] = ()

    # -----------------------------------------------------------------
    # Ρύθμιση απεικόνισης
    # -----------------------------------------------------------------

    main_chart_type: Literal[
        "candlestick",
        "line",
    ] = "candlestick"

    height: int = 900

    show_range_slider: bool = False

    main_chart_height_ratio: float = 0.60

    def build(
        self,
        df: pd.DataFrame,
    ) -> go.Figure:
        """
        Δημιουργεί και επιστρέφει το interactive Plotly figure.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το market dataset που θα απεικονιστεί.

            Το DataFrame πρέπει να περιέχει:

            - timestamp_column,
            - όλες τις main_chart columns,
            - όλες τις panel columns.

        Επιστρέφει
        -------
        plotly.graph_objects.Figure
            Το ολοκληρωμένο interactive chart.

        Εξαιρέσεις
        ------
        TypeError
            Αν το input δεν είναι pandas DataFrame.

        ValueError
            Αν:

            - λείπουν required columns,
            - κάποιο panel είναι κενό,
            - το main_chart είναι κενό,
            - το main_chart_height_ratio δεν είναι έγκυρο,
            - candlestick mode χρησιμοποιείται χωρίς OHLC columns.

        Σημειώσεις
        -----
        Η σειρά των stages είναι:

        1. input validation
        2. subplot-layout calculation
        3. figure creation
        4. main-chart rendering
        5. dynamic-panel rendering
        6. global layout configuration
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος εισόδου γραφήματος
        # -------------------------------------------------------------
        #
        # Πριν δημιουργήσουμε οποιοδήποτε Plotly object,
        # ελέγχουμε ότι το requested chart μπορεί πράγματι
        # να κατασκευαστεί από το συγκεκριμένο DataFrame.
        #
        # Έτσι αποφεύγουμε cryptic Plotly errors αργότερα
        # στη rendering διαδικασία.
        #
        self._validate_input(df)

        # -------------------------------------------------------------
        # Στάδιο 2: Υπολογισμός δομής subplots
        # -------------------------------------------------------------
        #
        # Έχουμε πάντα:
        #
        #     1 main chart
        #
        # και επιπλέον:
        #
        #     len(self.panels)
        #
        # δευτερεύοντα panels.
        #
        # Άρα:
        #
        # total_rows = 1 + number_of_panels
        #
        total_rows = 1 + len(self.panels)

        # Τα row heights υπολογίζονται δυναμικά.
        #
        # Αν δεν υπάρχουν panels:
        #
        #     [1.0]
        #
        # Αν υπάρχουν, το main chart παίρνει
        # main_chart_height_ratio και ο υπόλοιπος χώρος
        # μοιράζεται ισόποσα στα panels.
        #
        row_heights = self._calculate_row_heights()

        # -------------------------------------------------------------
        # Στάδιο 3: Δημιουργία figure με Plotly subplots
        # -------------------------------------------------------------
        #
        # shared_xaxes=True
        # -----------------
        # Όλα τα panels χρησιμοποιούν linked χρονικό άξονα.
        #
        # Αυτό σημαίνει ότι όταν κάνουμε zoom σε συγκεκριμένο
        # χρονικό interval, όλα τα panels παραμένουν
        # χρονικά ευθυγραμμισμένα.
        #
        # Αυτή είναι βασική συμπεριφορά professional
        # χρηματοοικονομικά interfaces γραφημάτων.
        #
        figure = make_subplots(
            rows=total_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=row_heights,
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Απόδοση κύριου γραφήματος
        # -------------------------------------------------------------
        #
        # Το main chart έχει διαφορετική semantic ευθύνη
        # από τα secondary panels.
        #
        # Μπορεί να είναι:
        #
        # - candlestick
        # - collection από line traces
        #
        if self.main_chart_type == "candlestick":

            self._add_candlestick_main_chart(
                figure=figure,
                df=df,
            )

        else:

            self._add_line_main_chart(
                figure=figure,
                df=df,
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Απόδοση δυναμικών δευτερευόντων panels
        # -------------------------------------------------------------
        #
        # Το πρώτο secondary panel βρίσκεται στο row=2,
        # επειδή το row=1 ανήκει στο main chart.
        #
        # enumerate(..., start=2)
        # -----------------------
        # Μας δίνει:
        #
        # panel 1 -> row 2
        # panel 2 -> row 3
        # panel 3 -> row 4
        #
        for row_number, panel_columns in enumerate(
            self.panels,
            start=2,
        ):

            self._add_panel(
                figure=figure,
                df=df,
                row_number=row_number,
                columns=panel_columns,
            )

        # -------------------------------------------------------------
        # Στάδιο 6: Καθολικό layout γραφήματος
        # -------------------------------------------------------------
        #
        # Το hovermode="x unified" οργανώνει τις hover
        # πληροφορίες γύρω από κοινή x-position.
        #
        # Αυτό είναι ιδιαίτερα χρήσιμο όταν πολλά traces
        # μοιράζονται το ίδιο timestamp.
        #
        figure.update_layout(
            height=self.height,
            hovermode="x unified",
            template="plotly_dark",
            margin=dict(
                l=50,
                r=30,
                t=40,
                b=40,
            ),
        )

        # Ο range slider ανήκει στον πρώτο x-axis,
        # δηλαδή στο main financial chart.
        #
        figure.update_xaxes(
            rangeslider_visible=self.show_range_slider,
            row=1,
            col=1,
        )

        return figure

    def show(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Δημιουργεί και εμφανίζει το chart.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το market dataset που θέλουμε να απεικονίσουμε.

        Επιστρέφει
        -------
        None
            Το Plotly figure εμφανίζεται μέσω figure.show().

        Σημειώσεις
        -----
        Η method είναι convenience public API για notebooks.

        Αν θέλουμε πρόσθετο customization, μπορούμε αντίθετα
        να χρησιμοποιήσουμε:

            figure = chart.build(df)

        και μετά να τροποποιήσουμε το returned Plotly figure.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Κατασκευή
        # -------------------------------------------------------------

        figure = self.build(df)

        # -------------------------------------------------------------
        # Στάδιο 2: Εμφάνιση
        # -------------------------------------------------------------

        figure.show()

    def _validate_input(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι το chart configuration είναι συμβατό με το DataFrame.
        """

        # -------------------------------------------------------------
        # 1. DataFrame type
        # -------------------------------------------------------------

        if not isinstance(df, pd.DataFrame):

            raise TypeError(
                "Expected a pandas DataFrame, "
                f"got {type(df).__name__!r}."
            )

        # -------------------------------------------------------------
        # 2. Main-chart configuration
        # -------------------------------------------------------------

        if not self.main_chart:

            raise ValueError(
                "main_chart must contain at least one column."
            )

        # -------------------------------------------------------------
        # 3. Panel configuration
        # -------------------------------------------------------------

        for panel_index, panel_columns in enumerate(
            self.panels,
            start=1,
        ):

            if not panel_columns:

                raise ValueError(
                    f"Panel {panel_index} contains no columns."
                )

        # -------------------------------------------------------------
        # 4. Height-ratio validation
        # -------------------------------------------------------------
        #
        # Το ratio έχει νόημα ως fraction:
        #
        #     0 < ratio < 1
        #
        # όταν υπάρχουν secondary panels.
        #
        if self.panels:

            if not 0 < self.main_chart_height_ratio < 1:

                raise ValueError(
                    "main_chart_height_ratio must be between "
                    "0 and 1 when panels are present."
                )

        # -------------------------------------------------------------
        # 5. Required-column collection
        # -------------------------------------------------------------
        #
        # Χρησιμοποιούμε set ώστε:
        #
        # - να αφαιρούνται duplicates,
        # - να μπορούμε να κάνουμε εύκολα set difference.
        #
        required_columns = {
            self.timestamp_column,
            *self.main_chart,
        }

        for panel_columns in self.panels:

            required_columns.update(
                panel_columns
            )

        available_columns = set(
            df.columns
        )

        missing_columns = (
            required_columns
            - available_columns
        )

        if missing_columns:

            raise ValueError(
                "Chart requires columns that are missing "
                f"from the DataFrame: {sorted(missing_columns)}"
            )

        # -------------------------------------------------------------
        # 6. Candlestick OHLC requirements
        # -------------------------------------------------------------
        #
        # Για candlestick representation απαιτούνται
        # τέσσερις διαφορετικές price dimensions:
        #
        # open
        # high
        # low
        # close
        #
        if self.main_chart_type == "candlestick":

            required_ohlc = {
                "open",
                "high",
                "low",
                "close",
            }

            main_columns = set(
                self.main_chart
            )

            missing_ohlc = (
                required_ohlc
                - main_columns
            )

            if missing_ohlc:

                raise ValueError(
                    "Candlestick main chart requires "
                    "open/high/low/close in main_chart. "
                    f"Missing: {sorted(missing_ohlc)}"
                )

    def _calculate_row_heights(
        self,
    ) -> list[float]:
        """
        Υπολογίζει τα relative heights του main chart και των panels.
        """

        # -------------------------------------------------------------
        # 1. No secondary panels
        # -------------------------------------------------------------
        #
        # Αν έχουμε μόνο main chart, αυτό καταλαμβάνει
        # ολόκληρο το plotting area.
        #
        if not self.panels:

            return [1.0]

        # -------------------------------------------------------------
        # 2. Remaining panel space
        # -------------------------------------------------------------
        #
        # Αν:
        #
        # main_chart_height_ratio = 0.60
        #
        # τότε:
        #
        # panel_space = 1.0 - 0.60 = 0.40
        #
        remaining_height = (
            1.0
            - self.main_chart_height_ratio
        )

        # -------------------------------------------------------------
        # 3. Equal distribution across panels
        # -------------------------------------------------------------
        #
        # Για N panels:
        #
        # panel_height =
        #
        #     remaining_height / N
        #
        panel_height = (
            remaining_height
            / len(self.panels)
        )

        # -------------------------------------------------------------
        # 4. Final row-height sequence
        # -------------------------------------------------------------
        #
        # Παράδειγμα για δύο panels:
        #
        # main ratio = 0.60
        #
        # result:
        #
        # [
        #     0.60,
        #     0.20,
        #     0.20,
        # ]
        #
        return [
            self.main_chart_height_ratio,
            *[
                panel_height
                for _ in self.panels
            ],
        ]

    def _add_candlestick_main_chart(
        self,
        figure: go.Figure,
        df: pd.DataFrame,
    ) -> None:
        """
        Προσθέτει candlestick trace και optional overlays.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: OHLC candlestick trace
        # -------------------------------------------------------------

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

        # -------------------------------------------------------------
        # Στάδιο 2: Εντοπισμός στηλών overlay
        # -------------------------------------------------------------
        #
        # Οι OHLC columns χρησιμοποιούνται ήδη από
        # το candlestick trace.
        #
        # Οτιδήποτε άλλο υπάρχει στο main_chart θεωρείται
        # overlay γραμμής.
        #
        ohlc_columns = {
            "open",
            "high",
            "low",
            "close",
        }

        overlay_columns = [
            column
            for column in self.main_chart
            if column not in ohlc_columns
        ]

        # -------------------------------------------------------------
        # Στάδιο 3: Προσθήκη overlays
        # -------------------------------------------------------------

        for column in overlay_columns:

            figure.add_trace(
                go.Scatter(
                    x=df[self.timestamp_column],
                    y=df[column],
                    mode="lines",
                    name=column,
                ),
                row=1,
                col=1,
            )

    def _add_line_main_chart(
        self,
        figure: go.Figure,
        df: pd.DataFrame,
    ) -> None:
        """
        Προσθέτει line traces στο main chart.
        """

        # Κάθε requested main-chart column γίνεται
        # ανεξάρτητο Plotly Scatter trace με mode="lines".
        #
        # Το go.Scatter χρησιμοποιείται από το Plotly
        # τόσο για scatter όσο και για line plots,
        # ανάλογα με το mode parameter.
        #
        for column in self.main_chart:

            figure.add_trace(
                go.Scatter(
                    x=df[self.timestamp_column],
                    y=df[column],
                    mode="lines",
                    name=column,
                ),
                row=1,
                col=1,
            )

    def _add_panel(
        self,
        figure: go.Figure,
        df: pd.DataFrame,
        row_number: int,
        columns: tuple[str, ...],
    ) -> None:
        """
        Προσθέτει ένα secondary panel στο Plotly figure.

        Κάθε column σχεδιάζεται ως ξεχωριστή line trace.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Προσθήκη κάθε ζητούμενης στήλης panel
        # -------------------------------------------------------------
        #
        # Ένα panel μπορεί να περιέχει:
        #
        # μία column:
        #
        #     ("volatility_20",)
        #
        # ή πολλές:
        #
        #     (
        #         "simple_return",
        #         "log_return",
        #     )
        #
        for column in columns:

            figure.add_trace(
                go.Scatter(
                    x=df[self.timestamp_column],
                    y=df[column],
                    mode="lines",
                    name=column,
                ),
                row=row_number,
                col=1,
            )


__all__ = [
    "MarketChart",
]
