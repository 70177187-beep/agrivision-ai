from io import BytesIO
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image as Photo, Paragraph, SimpleDocTemplate, Spacer

from .knowledge import CAM, LIMIT, OUTCOMES, UNCERTAIN, UNSUPPORTED, WARNINGS, entry

def report(scan, original, heatmap, language):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, title="AgriVision AI | " + scan.name)
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#135d42")
    ur = language == "ur"
    story = [Paragraph("AgriVision AI", styles["Title"])]
    def paragraph(text, style="BodyText"):
        story.extend([Paragraph(escape(str(text)), styles[style]), Spacer(1, 8)])

    def photo(path):
        with Image.open(path) as image:
            image.thumbnail((380, 230))
            width, height = image.size
        story.extend([Photo(str(path), width=width, height=height), Spacer(1, 12)])

    paragraph("Fasal ki jaanch" if ur else "Crop screening report", "Heading1")
    paragraph(scan.name)
    paragraph(scan.created.isoformat(timespec="seconds") + " UTC")
    paragraph(LIMIT[ur])
    photo(original)
    result = scan.result
    prediction = result["prediction"]
    paragraph(OUTCOMES[result["status"]][ur], "Heading2")
    if prediction:
        paragraph(f'{prediction["crop"]} / {prediction["disease"]}', "Heading2")
    else:
        paragraph((UNSUPPORTED if result["status"] == "unsupported" else UNCERTAIN)[ur])
    paragraph(f'Model {result["model_version"]} · {scan.duration_ms:.0f} ms')
    if prediction:
        score_title = ("Calibrated model scores", "Calibrated model ke scores") if result.get("calibrated") else ("Model scores", "Model ke scores")
        paragraph(score_title[ur], "Heading2")
        for candidate in result["candidates"]:
            score = "<100%" if candidate["confidence"] >= 0.9995 else f'{candidate["confidence"]:.1%}'
            paragraph(f'{candidate["crop"]} / {candidate["disease"]} · {score}')
    for warning in result["warnings"]:
        paragraph(WARNINGS[warning][ur])
    knowledge = entry(prediction["label"], language) if prediction else None
    if knowledge:
        paragraph("Bemari ki aam maloomat" if ur else "General disease information", "Heading2")
        for key in ("description", "symptoms", "management"):
            paragraph(knowledge[key])
        for link in knowledge["sources"]:
            paragraph(link)
    if heatmap:
        paragraph("Grad-CAM", "Heading2")
        paragraph(CAM[ur])
        photo(heatmap)
    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.drawRightString(document.pagesize[0] - 50, 35, str(document.page))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()

