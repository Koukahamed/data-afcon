import pypandoc
import os

def convert_md_to_pdf(input_md_path, output_pdf_path):

    print(f"📄 Conversion en cours : {input_md_path}")

    # Télécharger pandoc automatiquement si absent
    try:
        pypandoc.get_pandoc_version()
    except OSError:
        print("⬇️ Téléchargement de Pandoc...")
        pypandoc.download_pandoc()

    # Création dossier
    os.makedirs(os.path.dirname(output_pdf_path), exist_ok=True)

    # Conversion
    pypandoc.convert_file(
        input_md_path,
        "pdf",
        outputfile=output_pdf_path,
        extra_args=[
            "--pdf-engine=xelatex",
            "--standalone"
        ]
    )

    print(f"✅ PDF généré : {output_pdf_path}")


if __name__ == "__main__":
    input_md = r"C:\Users\hamed.savadogo\Documents\hamed\perso\afcon_football_analysis\report\can_prediction_report.md"
    output_pdf = r"C:\Users\hamed.savadogo\Documents\hamed\perso\afcon_football_analysis\report\can_prediction_report.pdf"

    convert_md_to_pdf(input_md, output_pdf)
