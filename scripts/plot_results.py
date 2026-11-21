"""Regenerate publication figures from released CSVs and fixed example PNGs."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/figures'
SCENES = ['Re10k-1', 'Dl3dv-2', 'Waymo-405841']
COLORS = ['#64748b', '#2563eb', '#e58636']

def rows(name):
    with (ROOT/'results'/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
        'savefig.facecolor':'white'})
    data=rows('part1_final.csv')
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
    for ax,metric in zip(axs,['PSNR','SSIM','LPIPS']):
        for j,method in enumerate(['COLMAP','VGGT','VGGT-Ω']):
            values=[float(next(r[metric] for r in data if r['scene']==s and r['method']==method)) for s in SCENES]
            bars=ax.bar(np.arange(3)+(j-1)*.24, values, width=.22, label=method,color=COLORS[j])
            ax.bar_label(bars,fmt='%.1f' if metric=='PSNR' else '%.2f',fontsize=8,padding=3)
        ax.set_xticks(range(3),['Re10k','DL3DV','Waymo'])
        ax.set_title(metric+(' (lower is better)' if metric=='LPIPS' else ' (higher is better)'))
        ax.set_ylim(0,ax.get_ylim()[1]*1.13)
        ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    axs[0].set_ylabel('PSNR (dB)');axs[0].legend(fontsize=8,loc='upper left')
    fig.suptitle('Part 1 · Required scenes · 30k · Unified image metrics',fontsize=15)
    fig.savefig(OUT/'part1_required.png',dpi=170);plt.close(fig)

    data=rows('part3_main.csv')
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),layout='constrained')
    for ax,metric in zip(axs,['PSNR','SSIM','LPIPS']):
        for j,variant in enumerate(['gated','direct']):
            values=[]
            for scene in SCENES:
                subset=[r for r in data if r['scene']==scene and r['round']=='2']
                control=float(next(r[metric] for r in subset if r['variant']=='control'))
                values.append(float(next(r[metric] for r in subset if r['variant']==variant))-control)
            bars=ax.bar(np.arange(3)+(j-.5)*.30,values,width=.28,label=variant,color=COLORS[j+1])
            for bar,val in zip(bars,values):
                ax.annotate(f'{val:+.4f}',(bar.get_x()+bar.get_width()/2,val),xytext=(0,4 if val>=0 else -4),textcoords='offset points',ha='center',va='bottom' if val>=0 else 'top',fontsize=8)
        ax.axhline(0,color='#475569',linewidth=.8)
        ax.set_xticks(range(3),['Re10k','DL3DV','Waymo'])
        ax.set_title('Δ'+metric+(' (negative is better)' if metric=='LPIPS' else ' (positive is better)'))
        lo,hi=ax.get_ylim();span=hi-lo;ax.set_ylim(lo-.2*span,hi+.2*span)
        ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
    axs[0].legend(fontsize=8)
    fig.suptitle('Part 3 · Round 2 minus real-only control · Seed 0',fontsize=15)
    fig.savefig(OUT/'part3_round2.png',dpi=170);plt.close(fig)

    variants=['before','gs_left','da3_warp','da3_gain','development_gt']
    titles=['Before','Current: GS + single ref','DA3: warp only','DA3: gain gate','Development GT']
    fig,axs=plt.subplots(3,5,figsize=(14,8),layout='constrained')
    for i,scene in enumerate(SCENES):
        for j,(variant,title) in enumerate(zip(variants,titles)):
            ax=axs[i,j];ax.imshow(Image.open(ROOT/'assets/examples'/scene/(variant+'.png')))
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(title,fontsize=11)
            if j==0:ax.set_ylabel(scene,fontsize=11)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('Development diagnostic only · Middle preselected frame per scene · No 3D updates',fontsize=14)
    fig.savefig(OUT/'development_examples.png',dpi=140);plt.close(fig)
    print('Wrote 3 figures to assets/figures')

if __name__=='__main__':main()
