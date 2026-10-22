"""Render the H1/A1 model architecture diagram from verified model source."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'none'
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import patheffects

ROOT = Path(__file__).resolve().parent
COLORS = {
    'ink':'#19314A', 'muted':'#566B7B', 'edge':'#7C90A0',
    'frozen':'#EAF1F8', 'frozen_line':'#87A1B9',
    'train':'#E4F4EE', 'train_line':'#86BCA7',
    'fusion':'#FFF2DB', 'fusion_line':'#DAB678',
    'output':'#EBE7F7', 'output_line':'#A69BCB'
}
fig, ax = plt.subplots(figsize=(17,9.5), facecolor='white')
ax.set_xlim(0,17)
ax.set_ylim(0,9.5)
ax.set_axis_off()

def rect(x,y,w,h,fill,border,top,bottom='',fontsize=12, note_color=None):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.17', linewidth=1.55,facecolor=fill,edgecolor=border,zorder=3))
    cx=x+w/2
    if bottom:
        ax.text(cx,y+h*.61,top,ha='center',va='center',color=COLORS['ink'],size=fontsize,weight='semibold',zorder=4)
        ax.text(cx,y+h*.28,bottom,ha='center',va='center',color=note_color or COLORS['muted'],size=10,zorder=4,linespacing=1.22)
    else:
        ax.text(cx,y+h*.51,top,ha='center',va='center',color=COLORS['ink'],size=fontsize,weight='semibold',zorder=4)

def arr(start,end,via=None,color=None,width=1.75):
    color=color or COLORS['edge']
    pts=[start]+list(via or [])+[end]
    for a,b in zip(pts[:-2],pts[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=width,zorder=1,solid_capstyle='round')
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=17,lw=width,color=color,zorder=2,shrinkA=0,shrinkB=0))

ax.text(.53,9.03,'Gated spatial correction model',fontsize=23,fontweight='bold',color=COLORS['ink'],va='center')
ax.text(.55,8.62,'Original CNN preserved  |  H1 tests self-attention  |  A1 disables the attention update',fontsize=12,color=COLORS['muted'])
ax.plot([.5,16.5],[8.32,8.32],color='#E5ECF0',lw=1.2)

# Lane headings and backgrounds
ax.add_patch(FancyBboxPatch((8.52,5.75),5.85,2.1,boxstyle='round,pad=0.02,rounding_size=0.20',fc='#F7F9FC',ec='#E2EAF1',lw=1.0,zorder=0))
ax.add_patch(FancyBboxPatch((5.86,1.63),10.64,2.22,boxstyle='round,pad=0.02,rounding_size=0.20',fc='#F5FAF8',ec='#DCECE4',lw=1.0,zorder=0))
ax.text(8.77,7.6,'FROZEN CNN PATH',fontsize=9.5,weight='bold',color='#5F7D96',zorder=4)
ax.text(6.10,3.63,'TRAINABLE SPATIAL BRANCH',fontsize=9.5,weight='bold',color='#397B64',zorder=4)

rect(.5,4.45,1.95,1.22,'#F4F6F8','#9FB1C1','Input image','64 × 64 grayscale')
rect(2.85,4.45,2.32,1.22,COLORS['frozen'],COLORS['frozen_line'],'Frozen CNN','Convolutional blocks 1 to 3')
rect(5.55,4.45,2.43,1.22,COLORS['frozen'],COLORS['frozen_line'],'Spatial feature map','8 × 8 × 128')
arr((2.45,5.06),(2.85,5.06));arr((5.17,5.06),(5.55,5.06))

rect(8.80,6.24,2.66,1.08,COLORS['frozen'],COLORS['frozen_line'],'CNN block 4','4 × 4 × 128')
rect(11.78,6.24,2.62,1.08,COLORS['frozen'],COLORS['frozen_line'],'Original classifier','Flatten, Dense 256, 3 logits')
arr((7.98,5.42),(9.17,6.24),via=[(8.28,5.42),(8.28,6.10)])
arr((11.46,6.78),(11.78,6.78))

rect(6.10,2.08,2.38,1.13,COLORS['train'],COLORS['train_line'],'Spatial tokens','64 × 64; learned positions')
rect(8.77,2.08,3.02,1.13,COLORS['train'],COLORS['train_line'],'Attention and FFN','H1: 4 heads on  |  A1: update off')
rect(12.10,2.08,3.05,1.13,COLORS['train'],COLORS['train_line'],'Spatial readout','2 × 2 pool, Dense 64, 3 logits')
arr((6.50,4.45),(6.50,3.21))
arr((8.48,2.645),(8.77,2.645));arr((11.79,2.645),(12.10,2.645))

rect(14.35,4.45,2.14,1.17,COLORS['fusion'],COLORS['fusion_line'],'Gated fusion','CNN logits + gate × delta')
rect(14.35,6.36,2.14,.99,COLORS['output'],COLORS['output_line'],'Softmax','Three image labels')
arr((13.09,6.24),(14.35,5.05),via=[(13.09,5.93),(13.93,5.93),(13.93,5.05)])
arr((14.20,3.21),(15.3,4.45),via=[(14.20,3.91),(15.3,3.91)])
arr((15.42,5.62),(15.42,6.36))

ax.text(15.53,3.44,'Gate starts at 0.1',ha='center',size=10.5,color='#A16F30',zorder=4)
ax.text(.62,3.73,'Fit only: crop-preserving shifts up to 2 pixels',fontsize=10.5,color=COLORS['muted'])

ax.plot([.52,16.48],[1.18,1.18],color='#E5ECF0',lw=1.2)
ax.text(.55,.77,'H1 and A1 use identical fold assignments, starting weights and training settings. All original CNN weights remain frozen.',fontsize=10.2,color=COLORS['muted'])
ax.text(.55,.47,'The trained attention-disabled control A1 achieved the higher five-seed mean. Attention-specific improvement was not established.',fontsize=10.2,color=COLORS['muted'])
fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
for fmt in ['svg','pdf','png']:
    kw={'facecolor':'white','bbox_inches':'tight','pad_inches':.12}
    if fmt=='png':kw['dpi']=360
    fig.savefig(ROOT/f'model_architecture.{fmt}',format=fmt,**kw)
plt.close(fig)
