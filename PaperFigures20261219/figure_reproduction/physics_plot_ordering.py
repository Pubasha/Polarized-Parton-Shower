"""Render the saved ordering study with shared manuscript typography."""
from pathlib import Path
import json
import numpy as np
from paper_plot_style import configure, WIDTH, SINGLE_WIDTH, COLORS, series, save, grid
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
EDGES=np.array([8.,12.,16.,22.,30.,45.])
COLORS_=[COLORS['angular'],COLORS['kt'],COLORS['virtuality']]
LABELS=['Angular',r'$k_\perp$','Virtuality inspired']

def draw_pair(top,bottom,data,name):
    value,error=np.asarray(data['combined']),np.asarray(data['combined_se'])
    ratio,rse=np.asarray(data['ratio_to_angular']),np.asarray(data['ratio_to_angular_se'])
    for index in range(3):
        series(top,EDGES,value[index],error[index],COLORS_[index],LABELS[index])
    series(top,EDGES,np.asarray(data['dense_lo']),color='.35',label='Born',ls='--')
    for index in (1,2):
        series(bottom,EDGES,ratio[index],rse[index],COLORS_[index])
    bottom.set(xlabel=r'Jet $p_T$ [GeV]',xlim=(8,45),xticks=[10,20,30,40],ylabel='Ratio')
    bottom.axhline(1,color='.4',ls=':',lw=.7)
    if name=='ALL':
        top.set(ylabel=r'$A_{LL}$',ylim=(0,.045),yticks=[0,.01,.02,.03,.04])
        bottom.set(ylim=(.89,1.09),yticks=[.9,1,1.1])
    else:
        assert np.all(value-error>0)
        top.set_yscale('log')
        top.set_ylabel(r'$\mathrm{d}\Delta\sigma/\mathrm{d}p_T$ [nb/GeV]' if name=='numerator' else r'$\mathrm{d}\sigma/\mathrm{d}p_T$ [nb/GeV]')
        bottom.set(ylim=(.72,1.04),yticks=[.8,.9,1])
    for ax in (top,bottom): grid(ax)

def main():
    saved = np.load(ROOT/'provenance/pubasha_spectra.npz')
    def observable(name):
        return dict(combined=saved[name], combined_se=saved[name+'_se'],
                    ratio_to_angular=saved[name+'_ratio'], ratio_to_angular_se=saved[name+'_ratio_se'],
                    dense_lo=saved[name+'_LO'])
    configure()
    fig,axes=plt.subplots(2,2,figsize=(WIDTH,3.6),sharex='col',gridspec_kw={'height_ratios':[2.4,1],'hspace':.09})
    for col,name in enumerate(('numerator','denominator')):
        draw_pair(*axes[:,col],observable(name),name)
    handles, labels = axes[0,0].get_legend_handles_labels()
    order = [labels.index('Born')] + [i for i, label in enumerate(labels) if label != 'Born']
    axes[0,0].legend([handles[i] for i in order], [labels[i] for i in order],
                     loc='upper right',fontsize=8.5,labelspacing=.15)
    fig.subplots_adjust(left=.10,right=.985,bottom=.13,top=.985,wspace=.38)
    save(fig,'physics_ordering_spectra')
    data = observable('ALL')
    fig,(top,bottom)=plt.subplots(2,1,figsize=(SINGLE_WIDTH,3.15),sharex=True,
                                gridspec_kw={'height_ratios':[3,1],'hspace':.09})
    draw_pair(top,bottom,data,'ALL')
    bottom.set_ylim(.85,1.15)
    handles, labels = top.get_legend_handles_labels()
    order = [labels.index('Born')] + [i for i, label in enumerate(labels) if label != 'Born']
    top.legend([handles[i] for i in order], [labels[i] for i in order], loc='upper left')
    fig.subplots_adjust(left=.17,right=.98,bottom=.145,top=.985)
    save(fig,'ALL')

if __name__=='__main__': main()
