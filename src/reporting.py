"""Build the report and defense slides from available run outputs."""
import csv
import json

from .paths import FIGURES, META, REPORTS

SLIDES = [
    ("Used electric vehicle price prediction", "Market analysis of Washington plug-in vehicles",
     "French University in Armenia · Final Machine Learning assignment", None),
    ("Problem and motivation", "Estimate reported used BEV and PHEV sale prices in nominal USD.",
     "Intended use is a later sale estimate from vehicle characteristics.", None),
    ("Project objectives", "Audit the source, analyze the market and compare seven regressors.",
     "Evaluate a saved pipeline on later sales and inspect where it makes large errors.", None),
    ("Data source", "Washington State Department of Licensing title and registration activity.",
     "ODbL 1.0 · Positive sale_price is the reported amount paid.", None),
    ("API collection", "Inspect live metadata and filter used plug-in title records with reported prices.",
     "Stable date and row-ID ordering with bounded retries and resumable pages.", None),
    ("Dataset characteristics", "source_counts", "dataset", None),
    ("Cleaning and preprocessing", "Keep later resales, remove repeated sale records, and audit every exclusion.",
     "split", None),
    ("Market analysis", "Explore manufacturer medians, powertrain, mileage, age, range and monthly trends.",
     "eda", "price_distribution"),
    ("Regression algorithms", "Median baseline, Linear, Ridge, Lasso, Decision Tree, Random Forest and Gradient Boosting.",
     "Forward CV with compact hyperparameter grids limits tuning cost.", None),
    ("Evaluation metrics", "MAE and RMSE measure errors in USD. MSE emphasizes large deviations in USD squared.",
     "MAPE is sensitive to small prices. WAPE divides total absolute error by total reported price.", None),
    ("Model comparison", "Compare validation accuracy, temporal CV, generalization, interpretability and latency.",
     "comparison", "model_comparison"),
    ("Final model and test", "Freeze selection before evaluating the later test block.", "test", "actual_predicted"),
    ("Model interpretation", "Compare grouped MAE and residuals. Permutation tests model sensitivity to a feature.",
     "interpretation", "permutation_importance"),
    ("Limitations", "Washington geography, transaction reporting and changing market conditions limit transferability.",
     "Battery health, condition and trim can affect price. Associations do not establish causes.", None),
    ("Conclusions and future work", "Use a refreshed historical cohort and an external market for additional validation.",
     "Investigate battery health, alternate tail policies and calibrated prediction intervals.", None),
]


def read(name, default=None):
    path = REPORTS / name
    return json.loads(path.read_text()) if path.exists() else default


def run_content():
    status = json.loads(META.read_text())
    audit = read("cleaning_audit.json")
    tests = read("test_metrics.json")
    findings = read("eda_findings.json", [])
    interpretation = read("interpretation.json")
    comparison = REPORTS / "model_comparison.csv"
    snapshot = read("snapshot_verification.json")
    if not all([snapshot, audit, findings, tests, interpretation, comparison.exists()]):
        raise FileNotFoundError("Execute notebooks 01–09 before generating the empirical report.")
    sections = ["## Run evidence"]
    if not audit:
        sections.append("The terminal could not resolve the Washington API or PyPI. No source records, model predictions, model rankings, or empirical visualizations were produced.")
    else:
        sections.append(f"Collected {status['collected_rows']:,} rows on {status['collected_at_utc']}. "
                        f"The published view had {status['dataset_rows']:,} rows, including "
                        f"{status['matching_title_rows']:,} records that met the API title filter.")
        if snapshot:
            sections.append(f"The {snapshot['raw_columns']} raw columns include the Socrata row ID. "
                            f"Observed sale dates ran from {snapshot['earliest_sale']} "
                            f"through {snapshot['latest_sale']}. Title counts were "
                            + ", ".join(f"{key} {value:,}" for key, value in snapshot["title_counts"].items())
                            + ". Powertrain counts were "
                            + ", ".join(f"{key} {value:,}" for key, value in snapshot["powertrain_counts"].items()) + ".")
        sections.append("| Cleaning measure | Count |\n|---|---:|\n" + "\n".join(
            f"| {key.replace('_', ' ')} | {value:,} |" for key, value in audit.items()))
    profile_path = REPORTS / "descriptive_statistics.csv"
    if profile_path.exists():
        with profile_path.open(newline="") as stream:
            profile = list(csv.DictReader(stream))
        sections.append("### Raw numeric profile\n\n| Field | Mean | SD | Min | Median | Max |\n"
                        "|---|---:|---:|---:|---:|---:|\n" + "\n".join(
                            f"| {row['feature']} | " + " | ".join(
                                f"{float(row[key]):,.1f}" for key in ("mean", "std", "min", "50%", "max"))
                            + " |" for row in profile))
        sections.append("The raw range profile includes zero values. See the powertrain chart interpretation "
                        "for cleaned range coverage and the CSV profile for full percentiles and missingness.")
    for chart, note in findings:
        sections.append(f"### {chart.replace('_', ' ').title()}\n\n"
                        f"{note}\n\n![{chart}](figures/{chart}.png)")
    rows = []
    if comparison.exists():
        with comparison.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        fields = ["model", "train_mae", "validation_mae", "validation_mse", "validation_rmse",
                  "validation_r2", "cv_mae", "training_seconds", "prediction_seconds"]
        headings = ["Model", "Train MAE", "Val MAE", "Val MSE", "Val RMSE",
                    "Val R²", "CV MAE", "Fit sec", "Pred sec"]
        sections.append("### Development comparison\n\n| " + " | ".join(headings) + " |\n| "
                        + " | ".join(["---"] * len(fields)) + " |\n"
                        + "\n".join("| " + " | ".join(
                            [row["model"]] + [f"{float(row[field]):,.4g}" for field in fields[1:]]
                        ) + " |" for row in rows))
        sections.append("![Model comparison](figures/model_comparison.png)")
        selected = next(row for row in rows if row["selected"] == "True")
        best_val = min(rows, key=lambda row: float(row["validation_mae"]))
        best_cv = min(rows, key=lambda row: float(row["cv_mae"]))
        dummy = next(row for row in rows if row["model"] == "Dummy")
        sections.append(f"{selected['model']} was selected with validation MAE "
                        f"${float(selected['validation_mae']):,.2f}, CV MAE "
                        f"${float(selected['cv_mae']):,.2f} and a train-to-validation MAE gap of "
                        f"${float(selected['validation_train_gap']):,.2f}. "
                        f"The minimum validation MAE came from {best_val['model']} "
                        f"(${float(best_val['validation_mae']):,.2f}), while {best_cv['model']} "
                        f"had the lowest mean CV MAE (${float(best_cv['cv_mae']):,.2f}). "
                        f"The dummy validation MAE was ${float(dummy['validation_mae']):,.2f}. "
                        f"Tuning and training took {float(selected['training_seconds']):.2f} seconds "
                        f"for the selected estimator. Tuned settings were {selected['params']}. "
                        "The comparison CSV includes fold variability and the initial validation errors.")
        tail_model = min(rows, key=lambda row: float(row["validation_rmse"]))
        if tail_model["model"] != selected["model"]:
            sections.append(f"{tail_model['model']} had the lowest validation RMSE "
                            f"(${float(tail_model['validation_rmse']):,.0f} vs. "
                            f"${float(selected['validation_rmse']):,.0f} for {selected['model']}). "
                            "This favors it when large errors receive more weight. The selection rule "
                            "prioritized performance in average absolute dollars.")
    if tests:
        sections.append(f"### Test results · {tests['model']}\n\n"
                        "| Model | MAE | RMSE | MSE | R² | MAPE (%) | WAPE (%) |\n"
                        "|---|---:|---:|---:|---:|---:|---:|\n"
                        + "\n".join(f"| {label.replace('_', ' ')} | "
                                    + " | ".join(f"{tests[label][metric]:,.3f}" for metric in
                                                 ("mae", "rmse", "mse", "r2", "mape_percent", "wape_percent")) + " |"
                                    for label in ("selected_model", "dummy_median")))
        sections.append("Split windows: " + ", ".join(
            f"{label} {row['first_day']} to {row['last_day']} ({row['rows']:,} rows)"
            for label, row in tests["split"].items()) + ".")
        split_audit = tests["split_audit"]
        parts = split_audit["partitions"]
        sections.append(
            "### Split reconciliation\n\n"
            "| Group | Sale window | Vehicle overlap | Missing filing | Pre-sale filing | Late filing | Kept |\n"
            "|---|---:|---:|---:|---:|---:|---:|\n" + "\n".join(
                f"| {name} | {v['date_window_rows']:,} | {v['vehicle_overlap_exclusions']:,} | "
                f"{v['missing_filing_date_exclusions']:,} | {v['pre_sale_filing_exclusions']:,} | "
                f"{v['late_filing_exclusions']:,} | {v['kept_rows']:,} |" for name, v in parts.items()
            )
        )
        sections.append(f"Of {split_audit['eligible_rows']:,} cleaned sales, "
                        f"{split_audit['retained_rows']:,} entered the split and "
                        f"{split_audit['excluded_rows']:,} did not. Categories are sequential and do not overlap. "
                        "A filing on the cutoff date is treated as late. The later test window uses the "
                        "outcomes available in the frozen snapshot, without a further filing cutoff.")
        diag = tests["percentage_error_diagnostics"]
        sections.append(f"The {diag['low_price_rows']:,} test prices below "
                        f"${diag['low_price_threshold_usd']:,} accounted for "
                        f"{diag['low_price_share_of_mape_numerator_percent']:.1f}% of the model's summed "
                        "absolute percentage errors. All positive prices are still included in MAE, "
                        "MAPE and WAPE. WAPE does not divide by each transaction's price.")
        best_mae = tests["selected_model"]["mae"]
        baseline_mae = tests["dummy_median"]["mae"]
        relative = 100 * (baseline_mae - best_mae) / baseline_mae
        sections.append(f"Test MAE was ${best_mae:,.2f}, a {relative:.1f}% reduction relative to "
                        f"the training-median baseline (${baseline_mae:,.2f}). Reporting delays and "
                        "vehicle overlap checks reduce the development partitions below the nominal ratios.")
    if interpretation:
        sections.append(f"Mean residual was ${interpretation['average_residual_usd']:,.2f}. "
                        f"The highest permutation importance was {interpretation['highest_permutation_feature']}. "
                        f"The largest absolute miss was ${interpretation['largest_absolute_error_usd']:,.2f}.")
        sections.append(f"Median absolute error was ${interpretation['median_absolute_error_usd']:,.0f}; "
                        f"90% of absolute errors were at most ${interpretation['p90_absolute_error_usd']:,.0f}. "
                        f"Shuffling the leading input increased MAE by "
                        f"${interpretation['highest_permutation_mae_usd']:,.0f} on the permutation sample.")
        comments = {
            "actual_predicted": "The diagonal marks exact predictions. The most expensive observations can dominate RMSE.",
            "residuals": "Positive residuals indicate underestimation and negative residuals indicate overestimation.",
            "residual_vs_predicted": "Vertical spread shows how prediction errors vary across predicted price levels.",
            "permutation_importance": "Longer positive bars indicate a larger average increase in MAE after shuffling.",
            "subgroup_mae": "Manufacturer MAE reflects its sample, conditions and price distribution.",
            "decision_tree": "Shown splits route observations to groups with different predicted mean prices.",
        }
        for chart, note in comments.items():
            if (FIGURES / f"{chart}.png").exists():
                sections.append(f"{note}\n\n![{chart}](figures/{chart}.png)")
        with (REPORTS / "test_subgroups.csv").open(newline="") as stream:
            groups = list(csv.DictReader(stream))
        chosen = []
        for dimension in ("make", "age_band", "price_band"):
            matching = [group for group in groups if group["dimension"] == dimension]
            chosen.extend(sorted(matching, key=lambda group: int(group["size"]), reverse=True)[:5]
                          if dimension == "make" else matching)
        sections.append("| Dimension | Group | Test n | MAE (USD) |\n|---|---|---:|---:|\n" + "\n".join(
            f"| {row['dimension']} | {row['group']} | {row['size']} | ${float(row['mae_usd']):,.0f} |"
            for row in chosen))
        with (REPORTS / "largest_errors.csv").open(newline="") as stream:
            miss = next(csv.DictReader(stream))
        sections.append(f"The largest error was a {miss['make']} {miss['model']} recorded at "
                        f"${float(miss['sale_price']):,.0f}, with a prediction of ${float(miss['prediction']):,.0f}. "
                        "The record needs external verification to determine whether condition or price reporting explains the miss.")
    (REPORTS / "technical_report.md").write_text(
        (REPORTS / "report_methodology.md").read_text() + "\n" + "\n\n".join(sections) + "\n"
    )
    values = {
        "source_counts": (f"{status['dataset_rows']:,} published records and "
                          f"{status['matching_title_rows']:,} matching title transactions."),
        "dataset": (f"{audit['raw_rows']:,} collected rows and {audit['clean_rows']:,} eligible rows."
                    if audit else "Real row counts pending API access."),
        "split": ("After vehicle and filing checks: " + ", ".join(
            f"{part['rows']:,} {label}" for label, part in tests["split"].items()
        ) + ". Preprocessing is fitted separately within each training fold."),
        "eda": findings[0][1] if findings else "Observed distributions and trends pending data collection.",
        "comparison": (f"Lowest validation MAE: ${float(best_val['validation_mae']):,.0f}. "
                       f"Median baseline: ${float(dummy['validation_mae']):,.0f}."
                       if rows else "Comparison pending model fitting."),
        "test": (f"{tests['model']} · Test MAE ${tests['selected_model']['mae']:,.0f} · "
                 f"RMSE ${tests['selected_model']['rmse']:,.0f} · R² {tests['selected_model']['r2']:.3f}" if tests else "Test performance pending model fitting."),
        "interpretation": (f"Highest permutation importance: {interpretation['highest_permutation_feature']}."
                           if interpretation else "Feature importance and residuals pending held-out scoring."),
    }
    return [(title, values.get(line, line), values.get(detail, detail), chart)
            for title, line, detail, chart in SLIDES]


def generate():
    import re
    from pathlib import Path
    from html import escape
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Inches, Pt
    import reportlab
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    slides = run_content()
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    for number, (title, line, detail, chart) in enumerate(slides, 1):
        slide = deck.slides.add_slide(deck.slide_layouts[6])
        slide.background.fill.solid()
        slide.background.fill.fore_color.rgb = RGBColor.from_string("11233D")
        graphic = FIGURES / f"{chart}.png"
        has_graphic = chart and graphic.exists()
        for message, y, size, hue, width in [
            ("UFAR  /  MACHINE LEARNING", .55, 15, "75DED0", 12),
            (title, 1.28, 38, "FFFFFF", 12),
            (line, 2.8, 22, "E2EBF5", 5 if has_graphic else 11),
            (detail, 4.45, 21, "75DED0", 5 if has_graphic else 11),
            (f"{number:02}  /  {len(slides)}", 6.9, 13, "AABBD1", 12),
        ]:
            height = .4 if y > 6 else 1.55
            box = slide.shapes.add_textbox(Inches(.8), Inches(y), Inches(width), Inches(height))
            box.text_frame.word_wrap = True
            p = box.text_frame.paragraphs[0]
            p.text = message
            p.font.name = "Aptos"
            p.font.size = Pt(size)
            p.font.color.rgb = RGBColor.from_string(hue)
        if has_graphic:
            pic = slide.shapes.add_picture(str(graphic), Inches(6), Inches(2.4), width=Inches(6.5))
            if pic.height > Inches(4.25):
                ratio = Inches(4.25) / pic.height
                pic.width = int(pic.width * ratio)
                pic.height = Inches(4.25)
    deck.save(REPORTS / "presentation.pptx")

    styles = getSampleStyleSheet()
    fonts = Path(reportlab.__file__).parent / "fonts"
    pdfmetrics.registerFont(TTFont("Vera", str(fonts / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("VeraBold", str(fonts / "VeraBd.ttf")))
    styles["BodyText"].fontName = "Vera"
    for name in ("Title", "Heading2"):
        styles[name].fontName = "VeraBold"
        styles[name].textColor = colors.HexColor("#11233D")
        styles[name].keepWithNext = True
        styles[name].spaceAfter = 6
    story, rows = [], []

    def flush():
        if rows:
            table = Table([[Paragraph(escape(cell), styles["BodyText"]) for cell in row]
                           for row in rows], repeatRows=1, colWidths=[468 / len(rows[0])] * len(rows[0]))
            table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d2e9ed")),
                                       ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                       ("GRID", (0, 0), (-1, -1), .25, colors.lightgrey)]))
            if len(rows) <= 8:
                story.append(KeepTogether([table, Spacer(1, 8)]))
            else:
                story.extend([table, Spacer(1, 8)])
            rows.clear()

    for line in (REPORTS / "technical_report.md").read_text().splitlines():
        if line.startswith("|"):
            if set(line) - set("|- :"):
                rows.append([cell.strip() for cell in line.strip("|").split("|")])
            continue
        flush()
        if not line:
            continue
        if match := re.fullmatch(r"!\[.*?\]\((.*?)\)", line):
            picture = Image(str(REPORTS / match[1]))
            ratio = min(450 / picture.imageWidth, 360 / picture.imageHeight)
            picture.drawWidth, picture.drawHeight = picture.imageWidth * ratio, picture.imageHeight * ratio
            if len(story) >= 2 and isinstance(story[-2], Paragraph) and isinstance(story[-1], Spacer):
                start = len(story) - 2
                if start and isinstance(story[start - 1], Paragraph) and story[start - 1].style.name == "Heading2":
                    start -= 1
                caption = story[start:]
                del story[start:]
            else:
                caption = []
            story.append(KeepTogether([*caption, picture, Spacer(1, 8)]))
            continue
        marker = len(line) - len(line.lstrip("#"))
        line = re.sub(r"\[([^]]+)\]\(([^)]+)\)",
                      lambda item: f'<link href="{escape(item[2])}">{escape(item[1])}</link>',
                      escape(line.lstrip("# ").replace("**", "")))
        story.append(Paragraph(line, styles["Title" if marker == 1 else "Heading2" if marker else "BodyText"]))
        if not marker:
            story.append(Spacer(1, 6))
    flush()
    SimpleDocTemplate(str(REPORTS / "technical_report.pdf")).build(story)


if __name__ == "__main__":
    generate()
