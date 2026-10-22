"""Mechanical export checks and preview creation; human visual review is separate."""
from pathlib import Path
import json, hashlib, subprocess, xml.etree.ElementTree as ET
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    out=ROOT/'figures/Pass6'; previews=ROOT/'figure_previews';previews.mkdir(exist_ok=True)
    deps=json.loads((out/'FIGURE_DEPENDENCIES.json').read_text())
    assert all(sha(ROOT/p)==h for p,h in deps.items())
    records=[]
    for png in sorted(out.glob('*.png')):
        with Image.open(png) as im:
            im.load();dpi=im.info.get('dpi');assert dpi and all(abs(d-600)<1 for d in dpi)
            dims=im.size;im.thumbnail((1500,1100));im.convert('RGB').save(previews/(png.stem+'.jpg'),quality=93)
        svg=png.with_suffix('.svg'); tree=ET.parse(svg);ns={'s':'http://www.w3.org/2000/svg'}
        texts=tree.findall('.//s:text',ns);assert len(texts)>10;assert not tree.findall('.//s:image',ns)
        pdf=png.with_suffix('.pdf');r=subprocess.run(['pdfimages','-list',str(pdf)],capture_output=True,text=True,check=True)
        assert len(r.stdout.strip().splitlines())==2, r.stdout
        records.append({'stem':png.stem,'pixel_dimensions':dims,'dpi':dpi,'editable_SVG_text_nodes':len(texts),'PDF_raster_images':0,'files':{p.name:sha(p) for p in [png,svg,pdf]}})
    assert len(records)==4
    old=[]
    for p in sorted((ROOT/'reference/figures').iterdir()):
        if p.suffix in ['.svg','.pdf','.png']:
            rec={'file':p.name,'sha256':sha(p)}
            if p.suffix=='.png':
                with Image.open(p) as im:
                    im.load();dpi=im.info.get('dpi');assert dpi and all(abs(d-600)<1 for d in dpi)
                    rec.update(pixel_dimensions=im.size,dpi=dpi,decoded=True)
            elif p.suffix=='.pdf':
                listing=subprocess.run(['pdfimages','-list',str(p)],capture_output=True,text=True,check=True)
                assert len(listing.stdout.strip().splitlines())==2
                rec['PDF_raster_images']=0
            else:
                tree=ET.parse(p);ns={'s':'http://www.w3.org/2000/svg'};assert tree.findall('.//s:text',ns);assert not tree.findall('.//s:image',ns)
                rec['editable_text']=True
            old.append(rec)
    assert len(old)==21
    status={'mechanical_status':'passed','new_figures':records,'preserved_Pass5_exports':old,'visual_review':'pending'}
    target=ROOT/'provenance/final_figure_qa.json'
    if target.exists():
        prior=json.loads(target.read_text())
        if prior.get('new_figures')==records and prior.get('visual_review')=='passed':status['visual_review']='passed';status['review_notes']=prior.get('review_notes','')
    target.write_text(json.dumps(status,indent=2)+'\n');print(json.dumps({'mechanical_status':'passed','visual_review':status['visual_review']}))
if __name__=='__main__':run()
