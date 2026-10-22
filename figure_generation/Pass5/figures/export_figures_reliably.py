"""Atomic, decoded readback export of unchanged Pass 5 scientific figures.

Added after evaluation solely to repair truncated filesystem PNG writes.
No data, metrics, model or training change. Recall legend moved below axes for readability.
"""
from pathlib import Path
import sys,io,json,hashlib
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import figures

def verified_save(fig,name,out):
    if name=='04_class_recall':
        ax=fig.axes[0];handles,labels=ax.get_legend_handles_labels();ax.get_legend().remove()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False)
    for ext in ['svg','pdf','png']:
        buffer=io.BytesIO()
        fig.savefig(buffer,format=ext,dpi=600,bbox_inches='tight',pad_inches=.12)
        data=buffer.getvalue()
        if ext=='png':
            with Image.open(io.BytesIO(data)) as im:im.load()
        p=out/f'{name}.{ext}';tmp=p.with_suffix(p.suffix+'.tmp')
        tmp.write_bytes(data);assert tmp.read_bytes()==data;tmp.replace(p)
        assert p.read_bytes()==data
    figures.plt.close(fig)

if __name__=='__main__':
    figures.save=verified_save
    figures.run()
    p=ROOT/'figures/FIGURE_DEPENDENCIES.json';d=json.loads(p.read_text())
    d[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    p.write_text(json.dumps(d,indent=2)+'\n')
