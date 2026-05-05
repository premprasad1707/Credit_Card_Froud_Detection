"""
export.py
CSV and PDF export utilities for anomaly reports.
"""

import io
import pandas as pd
from fpdf import FPDF
import logging

logger = logging.getLogger(__name__)


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


class AnomalyReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(220, 50, 50)
        self.cell(0, 10, "🚨 Anomaly Detection Report", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "Powered by AI Anomaly Detection Engine", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(4)
        self.set_draw_color(220, 50, 50)
        self.set_line_width(0.5)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(220, 50, 50)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def body(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def simple_table(self, df: pd.DataFrame, max_rows: int = 20):
        self.set_font("Helvetica", "B", 8)
        col_w = 180 / len(df.columns)
        for col in df.columns:
            self.cell(col_w, 6, str(col)[:16], border=1, align="C")
        self.ln()
        self.set_font("Helvetica", "", 8)
        for _, row in df.head(max_rows).iterrows():
            for val in row:
                self.cell(col_w, 5, str(val)[:16], border=1, align="C")
            self.ln()
        self.ln(3)


def generate_anomaly_report_pdf(
    summary: dict,
    metrics: dict,
    insights: list,
    anomaly_df: pd.DataFrame = None,
) -> bytes:
    pdf = AnomalyReportPDF()
    pdf.add_page()

    pdf.section_title("Dataset Summary")
    pdf.body(
        f"Total Records:     {summary.get('total_records', 'N/A')}\n"
        f"Total Anomalies:   {summary.get('total_anomalies', 'N/A')}\n"
        f"Anomaly Rate:      {summary.get('anomaly_rate', 'N/A')}%\n"
        f"Most Affected:     {summary.get('most_affected_feature', 'N/A')}\n"
        f"Feature Count:     {summary.get('n_features', 'N/A')}"
    )

    if metrics:
        pdf.section_title("Model Performance")
        for k, v in metrics.items():
            pdf.body(f"  {k}: {v}")

    if insights:
        pdf.section_title("AI Insights")
        for insight in insights:
            clean = insight.replace("**", "").replace("🔍", "").replace("⚡", "").replace("📊", "").replace("🔗", "").replace("⚠️", "")
            pdf.body(f"• {clean.strip()}")

    if anomaly_df is not None and not anomaly_df.empty:
        pdf.section_title(f"Anomaly Records (top {min(20, len(anomaly_df))})")
        pdf.simple_table(anomaly_df.head(20))

    return bytes(pdf.output())
