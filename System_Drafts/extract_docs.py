import os
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

# Paths
DESKTOP_DIR = Path("/home/1rv24mc091_sameerp/Desktop")
SCRATCH_DIR = Path("/home/1rv24mc091_sameerp/.gemini/antigravity/brain/eaf3ff14-3481-404b-b974-3ee3decd9682/scratch")
os.makedirs(SCRATCH_DIR, exist_ok=True)

def extract_docx_text(docx_path):
    """Extract text from a .docx file using standard library zipfile and xml."""
    try:
        with zipfile.ZipFile(docx_path) as z:
            xml_content = z.read("word/document.xml")
            root = ET.fromstring(xml_content)
            
            # Namespaces
            ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            
            paragraphs = []
            for p in root.findall('.//w:p', ns):
                texts = []
                for t in p.findall('.//w:t', ns):
                    if t.text:
                        texts.append(t.text)
                if texts:
                    paragraphs.append("".join(texts))
            return "\n".join(paragraphs)
    except Exception as e:
        return f"Error extracting DOCX: {e}"

def extract_pptx_text(pptx_path):
    """Extract text from a .pptx file slide by slide."""
    try:
        with zipfile.ZipFile(pptx_path) as z:
            # Let's find all slide files
            slide_files = sorted(
                [name for name in z.namelist() if name.startswith("ppt/slides/slide") and name.endswith(".xml")],
                key=lambda x: int(''.join(filter(str.isdigit, x)) or 0)
            )
            
            ns = {
                'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
                'p': 'http://schemas.openxmlformats.org/presentationml/2006/main'
            }
            
            slide_texts = []
            for idx, slide_file in enumerate(slide_files, 1):
                xml_content = z.read(slide_file)
                root = ET.fromstring(xml_content)
                
                texts = []
                for t in root.findall('.//a:t', ns):
                    if t.text:
                        texts.append(t.text)
                
                slide_texts.append(f"--- Slide {idx} ---")
                if texts:
                    slide_texts.append("\n".join(texts))
                else:
                    slide_texts.append("[No text found]")
            return "\n\n".join(slide_texts)
    except Exception as e:
        return f"Error extracting PPTX: {e}"

def main():
    # Files to process
    targets = [
        # PPT folder
        (DESKTOP_DIR / "ppt" / "EL crack and defect detection in solar panel.pptx", "el_crack_defect_solar_panel_ppt.txt"),
        (DESKTOP_DIR / "ppt" / "Phase II Major Project.pptx", "phase_ii_major_project_ppt.txt"),
        (DESKTOP_DIR / "ppt" / "Phase III Major Project.pptx", "phase_iii_major_project_ppt.txt"),
        (DESKTOP_DIR / "ppt" / "Sameer_phase1.pptx", "sameer_phase1_ppt.txt"),
        # Research Paper folder
        (DESKTOP_DIR / "Research Paper" / "HR template_Suman_Ghorai_163.docx", "hr_template_suman_ghorai.txt"),
        (DESKTOP_DIR / "Research Paper" / "Introduction.docx", "introduction_doc.txt"),
        # Report folder (only get first 1000 lines or summaries if too large, but we will write full or partial text)
        (DESKTOP_DIR / "Report" / "Major Project Report Format_2026 (1).docx", "major_project_report_format.txt"),
        (DESKTOP_DIR / "Report" / "finalmajor.docx", "finalmajor_report.txt"),
    ]
    
    summary = []
    
    for path, out_name in targets:
        if not path.exists():
            print(f"File not found: {path}")
            summary.append(f"File not found: {path.name}")
            continue
            
        print(f"Processing {path.name}...")
        if path.suffix == ".docx":
            text = extract_docx_text(path)
        elif path.suffix == ".pptx":
            text = extract_pptx_text(path)
        else:
            text = "Unsupported format"
            
        out_path = SCRATCH_DIR / out_name
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
            
        char_count = len(text)
        line_count = len(text.splitlines())
        print(f"Saved {out_name} ({char_count} chars, {line_count} lines)")
        summary.append(f"Processed {path.name} -> Saved to {out_name} ({char_count} chars)")
        
    # Write summary log
    with open(SCRATCH_DIR / "extraction_summary.txt", "w") as f:
        f.write("\n".join(summary))

if __name__ == "__main__":
    main()
