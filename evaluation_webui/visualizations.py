import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = px.colors.qualitative.Set2


def create_metrics_comparison_chart(frame: pd.DataFrame) -> go.Figure:
    metrics = ["Precision", "Recall", "F1", "Diversity", "Correctness", "Faithfulness"]
    figure = make_subplots(rows=2, cols=3, subplot_titles=metrics)
    results = frame.to_dict("records")

    for metric_index, metric in enumerate(metrics):
        row, column = divmod(metric_index, 3)
        for index, result in enumerate(results):
            label = result["Retriever"]
            figure.add_bar(
                name=label,
                x=[label],
                y=[result[metric]],
                marker_color=COLORS[index % len(COLORS)],
                showlegend=metric_index == 0,
                text=[f"{result[metric]:.1%}"],
                textposition="outside",
                row=row + 1,
                col=column + 1,
            )
    figure.update_yaxes(title_text="Score", range=[0, 1])
    figure.update_layout(height=600, title="Metrics by retriever", legend={"orientation": "h", "y": 1.1})
    return figure


def create_radar_chart(frame: pd.DataFrame) -> go.Figure:
    metrics = ["Precision", "Recall", "Diversity", "Correctness", "Faithfulness"]
    figure = go.Figure()
    for index, row in enumerate(frame.to_dict("records")):
        figure.add_scatterpolar(
            r=[row[metric] for metric in metrics + metrics[:1]],
            theta=metrics + metrics[:1],
            fill="toself",
            name=row["Retriever"],
            line_color=COLORS[index % len(COLORS)],
        )
    figure.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
        title="Retriever performance",
        height=500,
    )
    return figure
