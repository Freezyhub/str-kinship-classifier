"""The figures for the research pages.

Colours come from the validated categorical palette: slot 1 blue for the
headline measure, slot 2 orange for the second series. Both modes are declared,
because Streamlit may be in either and an automatic flip of light values on a
dark surface is not a dark palette.

Two rules are load-bearing here rather than decorative:

  * the model comparison is a dot plot, not a bar chart. The eight accuracies
    span 95.00% to 98.75%, and a bar chart must start at zero, which would
    render the whole comparison as eight bars of visually identical height. A
    dot plot may carry a clipped axis honestly.
  * the SHAP figure is a bar chart anchored at zero, because the paper gives an
    order rather than magnitudes and a bar invites comparison of lengths that
    the source supports only as a ranking.
"""

from typing import List, Sequence, Tuple

import plotly.graph_objects as go

# Categorical slots 1 and 2, light and dark.
BLUE = "#257de0"
BLUE_DARK = "#338ced"
ORANGE = "#f47230"
ORANGE_DARK = "#e76624"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e4e7eb"

STYLE = """
<style>
.viz { --accent:#257de0; --accent2:#f47230; --ink:#191919; --soft:#666666;
       --line:#d7dce1; --panel:#ffffff; }
@media (prefers-color-scheme: dark) {
  .viz { --accent:#338ced; --accent2:#e76624; --ink:#efefef; --soft:#9c9c9c;
         --line:#3a3f45; --panel:#1b1f24; }
}
.viz { color:var(--ink); font-family:'Source Sans Pro',system-ui,sans-serif; }

.viz .flow { display:flex; flex-wrap:wrap; gap:10px; }
.viz .stage { flex:1 1 150px; max-width:230px; border:1px solid var(--line);
  border-top:3px solid var(--accent); background:var(--panel);
  padding:10px 12px 12px; position:relative; }
.viz .stage .n { font-size:.68rem; letter-spacing:.09em; color:var(--soft);
  text-transform:uppercase; }
.viz .stage .h { font-weight:700; font-size:.95rem; margin:2px 0 5px; }
.viz .stage .d { font-size:.78rem; line-height:1.45; color:var(--soft); }

.viz .tiles { display:flex; flex-wrap:wrap; gap:10px; }
.viz .tile { flex:1 1 150px; border:1px solid var(--line); background:var(--panel);
  padding:12px 14px; }
.viz .tile .v { font-size:1.6rem; font-weight:700; color:var(--accent);
  line-height:1.1; }
.viz .tile .k { font-size:.8rem; font-weight:600; margin-top:3px; }
.viz .tile .s { font-size:.74rem; color:var(--soft); margin-top:2px;
  line-height:1.4; }

.viz .funnel { display:flex; flex-wrap:wrap; align-items:stretch; gap:0; }
.viz .fstep { flex:1 1 120px; border:1px solid var(--line); background:var(--panel);
  padding:11px 13px; margin-right:16px; position:relative; }
.viz .fstep:last-child { margin-right:0; }
.viz .fstep:after { content:""; position:absolute; right:-16px; top:50%;
  width:0; height:0; border-left:8px solid var(--line);
  border-top:7px solid transparent; border-bottom:7px solid transparent;
  transform:translateY(-50%); }
.viz .fstep:last-child:after { display:none; }
.viz .fstep .v { font-size:1.25rem; font-weight:700; }
.viz .fstep .k { font-size:.76rem; color:var(--soft); margin-top:2px; }
</style>
"""


def pipeline(stages: Sequence[Tuple[str, str]]) -> str:
    """The seven stages of the study as a flow."""
    cards = "".join(
        "<div class='stage'><div class='n'>Stage %d</div>"
        "<div class='h'>%s</div><div class='d'>%s</div></div>"
        % (number, name, text)
        for number, (name, text) in enumerate(stages, start=1))
    return STYLE + "<div class='viz'><div class='flow'>%s</div></div>" % cards


def tiles(items: Sequence[Tuple[str, str, str]]) -> str:
    """Headline figures. A number this important is not a chart."""
    cells = "".join(
        "<div class='tile'><div class='v'>%s</div><div class='k'>%s</div>"
        "<div class='s'>%s</div></div>" % (value, label, note)
        for value, label, note in items)
    return STYLE + "<div class='viz'><div class='tiles'>%s</div></div>" % cells


def funnel(steps: Sequence[Tuple[str, str]]) -> str:
    """How the dataset was built, step to step."""
    cells = "".join(
        "<div class='fstep'><div class='v'>%s</div><div class='k'>%s</div></div>"
        % (value, label) for value, label in steps)
    return STYLE + "<div class='viz'><div class='funnel'>%s</div></div>" % cells


def model_comparison(frame, dark: bool = False) -> go.Figure:
    """Accuracy and cross-validated F1 for all eight architectures.

    Sorted by accuracy, so the eye reads the ranking down the axis rather than
    out of the colour.
    """
    data = frame.sort_values("Accuracy")
    blue = BLUE_DARK if dark else BLUE
    orange = ORANGE_DARK if dark else ORANGE
    ink = "#efefef" if dark else INK
    soft = "#9c9c9c" if dark else INK_SOFT
    grid = "#3a3f45" if dark else GRID

    figure = go.Figure()
    # Connector first, so the markers sit on top of it.
    for model, accuracy, cv in zip(data["Model"], data["Accuracy"],
                                   data["CV F1 (weighted)"]):
        figure.add_shape(type="line", y0=model, y1=model,
                         x0=min(accuracy, cv), x1=max(accuracy, cv),
                         line=dict(color=grid, width=2), layer="below")
    figure.add_trace(go.Scatter(
        x=data["CV F1 (weighted)"], y=data["Model"], mode="markers",
        name="Cross-validated F1", marker=dict(size=11, color=orange,
                                               line=dict(width=2, color="#ffffff" if not dark else "#1b1f24")),
        hovertemplate="%{y}<br>Cross-validated F1 %{x:.2f}%<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=data["Accuracy"], y=data["Model"], mode="markers+text",
        name="Test accuracy", marker=dict(size=11, color=blue,
                                          line=dict(width=2, color="#ffffff" if not dark else "#1b1f24")),
        text=["%.2f%%" % value for value in data["Accuracy"]],
        textposition="middle right", textfont=dict(size=11, color=ink),
        hovertemplate="%{y}<br>Test accuracy %{x:.2f}%<extra></extra>"))

    figure.update_layout(
        template="simple_white", height=380,
        margin=dict(l=10, r=70, t=34, b=10),
        legend=dict(orientation="h", y=1.14, x=0, font=dict(color=ink)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ink),
    )
    figure.update_xaxes(range=[94, 100.6], ticksuffix="%", gridcolor=grid,
                        title=None, tickfont=dict(color=soft), zeroline=False)
    figure.update_yaxes(title=None, tickfont=dict(color=ink), showgrid=False)
    return figure


def shap_ranking(features: Sequence[Tuple[str, str, float]],
                 dark: bool = False) -> go.Figure:
    """The order SHAP put the features in."""
    names = [label for _, label, _ in features][::-1]
    values = [weight for _, _, weight in features][::-1]
    keys = [key for key, _, _ in features][::-1]
    blue = BLUE_DARK if dark else BLUE
    ink = "#efefef" if dark else INK
    soft = "#9c9c9c" if dark else INK_SOFT

    figure = go.Figure(go.Bar(
        x=values, y=names, orientation="h", marker=dict(color=blue),
        width=0.62, customdata=keys,
        hovertemplate="%{customdata}<br>%{y}<extra></extra>"))
    figure.update_layout(
        template="simple_white", height=300,
        margin=dict(l=10, r=20, t=16, b=10), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ink), bargap=0.38,
    )
    figure.update_xaxes(visible=False, range=[0, 1.06])
    figure.update_yaxes(title=None, tickfont=dict(color=ink), showgrid=False)
    return figure


RELATIONSHIP_LABELS = {
    "parent_child": "Parent-child",
    "full_sibs": "Full siblings",
    "second_degree": "Second degree",
    "unrelated": "Unrelated",
}


def correction_effect(frame, dark: bool = False) -> go.Figure:
    """Likelihood-ratio accuracy per class, before and after the arithmetic
    was corrected.

    A dot plot again, and for the same reason: the interesting movement is
    8.5 points inside a 0.72-0.98 band, which eight bars from zero would
    flatten into near-identical rectangles.
    """
    data = frame.iloc[::-1]
    blue = BLUE_DARK if dark else BLUE
    orange = ORANGE_DARK if dark else ORANGE
    ink = "#efefef" if dark else INK
    soft = "#9c9c9c" if dark else INK_SOFT
    grid = "#3a3f45" if dark else GRID
    surface = "#1b1f24" if dark else "#ffffff"
    names = [RELATIONSHIP_LABELS.get(name, name)
             for name in data["Relationship"]]

    figure = go.Figure()
    for name, before, after in zip(names, data["Accuracy before"],
                                   data["Accuracy after"]):
        figure.add_shape(type="line", y0=name, y1=name,
                         x0=min(before, after), x1=max(before, after),
                         line=dict(color=grid, width=2), layer="below")
    figure.add_trace(go.Scatter(
        x=data["Accuracy before"], y=names, mode="markers",
        name="Notebook's formulas",
        marker=dict(size=11, color=orange,
                    line=dict(width=2, color=surface)),
        hovertemplate="%{y}<br>Before %{x:.3f}<extra></extra>"))
    figure.add_trace(go.Scatter(
        x=data["Accuracy after"], y=names, mode="markers+text",
        name="Corrected",
        marker=dict(size=11, color=blue, line=dict(width=2, color=surface)),
        text=["%.3f" % value for value in data["Accuracy after"]],
        textposition="middle right", textfont=dict(size=11, color=ink),
        hovertemplate="%{y}<br>After %{x:.3f}<extra></extra>"))

    figure.update_layout(
        template="simple_white", height=300,
        margin=dict(l=10, r=70, t=34, b=10),
        legend=dict(orientation="h", y=1.22, x=0, font=dict(color=ink)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=ink),
    )
    figure.update_xaxes(range=[0.65, 1.04], gridcolor=grid, title=None,
                        tickformat=".2f", tickfont=dict(color=soft),
                        zeroline=False)
    figure.update_yaxes(title=None, tickfont=dict(color=ink), showgrid=False)
    return figure
