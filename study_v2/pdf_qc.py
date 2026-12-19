"""Render every final PDF page; use the PDF runtime with pypdf and pypdfium2."""
import json,hashlib,re
from pathlib import Path
from pypdf import PdfReader
import pypdfium2 as pdfium
from PIL import Image,ImageOps,ImageDraw
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    path=HERE.parent/'build/article.pdf';log=path.with_suffix('.log').read_text(encoding='utf-8',errors='replace')
    reader=PdfReader(path)
    doc=pdfium.PdfDocument(path)
    page_texts=[doc[i].get_textpage().get_text_range() for i in range(len(doc))]
    text='\n'.join(page_texts)
    errors={name:len(re.findall(pattern,log,re.I)) for name,pattern in {
        'overfull':r'Overfull \\[hv]box','undefined_reference':r'(?:reference|citation)[^\n]*undefined',
        'undefined_control':r'Undefined control sequence','missing_character':r'Missing character:'}.items()}
    assert not any(errors.values()),errors
    assert '\ufffd' not in text
    # Two em dashes belong to the unchanged official class, not the article prose.
    prose=text.replace('Аннотация —', 'Аннотация').replace('Ключевые слова —', 'Ключевые слова')
    assert '—' not in prose
    assert all(len(t)>200 for t in page_texts),'Suspicious blank page'
    target=HERE/'results/render';target.mkdir(parents=True,exist_ok=True)
    thumbs=[]
    for i,page in enumerate(doc):
        im=page.render(scale=1.65).to_pil();im.save(target/f'page_{i+1:02d}.png')
        im.thumbnail((495,700));canvas=Image.new('RGB',(515,735),'#d9dfe5');canvas.paste(im,((515-im.width)//2,25))
        ImageDraw.Draw(canvas).text((12,8),f'Page {i+1}',fill='black');thumbs.append(canvas)
    for first in range(0,len(thumbs),4):
        sheet=Image.new('RGB',(1030,1470),'white')
        for j,im in enumerate(thumbs[first:first+4]):sheet.paste(im,((j%2)*515,(j//2)*735))
        sheet.save(target/f'contact_{first//4+1:02d}.png')
    extracted=text.replace('\r\n', '\n').replace('\r', '\n')
    (HERE/'results/article_extracted.txt').write_bytes(extracted.encode('utf-8'))
    result=dict(automated_status='PASS',pages=len(reader.pages),pdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                log_checks=errors,replacement_characters=text.count('\ufffd'),em_dashes=text.count('—'),
                prose_em_dashes=prose.count('—'),official_class_em_dashes=2,
                rendered_pages=len(thumbs),visual_inspection_required=True)
    (HERE/'results/PDF_QC_AUTOMATED.json').write_text(json.dumps(result,indent=2));print(result)
