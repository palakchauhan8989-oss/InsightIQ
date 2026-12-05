from fpdf import FPDF

def create_pdf_report(kpis, ai_summary):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 12, "InsightIQ - Automated Executive BI Report", ln=True, align="C")
    pdf.ln(6)

    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "Key Performance Indicators", ln=True)
    pdf.set_font("Arial", "", 11)
    for key, val in kpis.items():
        pdf.cell(0, 8, f"- {key}: {val}", ln=True)

    pdf.ln(6)
    pdf.set_font("Arial", "B", 13)
    pdf.cell(0, 10, "AI Business Insights & Recommendations", ln=True)
    pdf.set_font("Arial", "", 11)
    clean_text = ai_summary.encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 7, clean_text)

    return pdf.output(dest="S").encode("latin-1")