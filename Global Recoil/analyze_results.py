"""Complete-coverage paired inference and unsmoothed recoil figures."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
from jet_observables import PT_EDGES, QT_EDGES, GEV2_TO_NB
from run_recoil import config_hash, seed_for


def load(directory, validation_sample=False):
    cfg = json.loads((directory/'configuration.json').read_text())
    if config_hash(cfg) != cfg['config_hash']:
        raise ValueError('Configuration hash mismatch')
    expected_groups = None  # Any complete declared campaign; no historic four-node restriction.
    analysis_sources = {}
    for name, expected in cfg['source_sha256'].items():
        actual = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if name == 'analyze_results.py':
            # Analysis is rerunnable; preserve its historical and current identities.
            # All generation modules and inputs must still match exactly.
            analysis_sources = dict(production_sha256=expected, current_sha256=actual,
                                    changed=actual != expected)
        elif actual != expected:
            raise ValueError(f'Source changed: {name}')
    cache_path = Path(cfg.get('pdf_cache_path', 'data/pdf_cache_nnpdf361.npz'))
    if not cache_path.is_absolute():
        cache_path = ROOT/cache_path
    if hashlib.sha256(cache_path.read_bytes()).hexdigest() != cfg['pdf_cache_sha256']:
        raise ValueError('PDF cache changed')
    nb = cfg['blocks']
    files = sorted(directory.glob('block_*.npz'))
    if [p.name for p in files] != [f'block_{i:05d}.npz' for i in range(nb)]:
        raise ValueError('Complete planned block coverage is required')
    group_ids = []
    group_paths = sorted(directory.glob('group_*.json'))
    if expected_groups is not None and [path.name for path in group_paths] != sorted(expected_groups):
        raise ValueError('All four exact planned production groups are required')
    for path in group_paths:
        group = json.loads(path.read_text())
        if group['config_hash'] != cfg['config_hash']:
            raise ValueError('Group hash mismatch')
        if expected_groups is not None and group['block_ids'] != expected_groups[path.name]:
            raise ValueError('Production group coverage differs from the frozen plan')
        group_ids.extend(group['block_ids'])
    if sorted(group_ids) != list(range(nb)):
        raise ValueError('Missing or overlapping worker groups')
    rows, controls, errors = [], [], []
    seconds, weights, spin_scores = [], [], []
    qhist = np.zeros((2, len(QT_EDGES)-1), dtype=np.int64)
    max_event_weight = 0.
    total_event_weight = 0.
    seeds = []
    for ib, path in enumerate(files):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d['metadata']))
            if (str(d['config_hash']) != cfg['config_hash'] or meta['block'] != ib
                    or meta.get('config_hash') != cfg['config_hash']
                    or meta.get('events') != cfg['events_per_block']):
                raise ValueError(f'Invalid block provenance {ib}')
            if int(d['hard_seed']) != seed_for(cfg['seed'], ib, 0, 0):
                raise ValueError('Seed mismatch')
            seeds.append(int(d['hard_seed']))
            n = cfg['events_per_block']
            if d['counts'].shape != (2,n,5) or d['conservation'].shape != (n,5):
                raise ValueError('Invalid event coverage')
            if d['event_u'].shape != (n,) or d['score'].shape != (n,):
                raise ValueError('Invalid event weight coverage')
            if not all(np.all(np.isfinite(d[key])) for key in ('event_u','score','conservation')):
                raise ValueError('Nonfinite event weights, scores or conservation diagnostics')
            raw_u = np.einsum('e,veb->vb', d['event_u'], d['counts'])
            raw_d = np.einsum('e,veb->vb', d['event_u']*d['score'], d['counts'])
            cu = d['event_u']@d['born_counts']
            cd = (d['event_u']*d['score'])@d['born_counts']
            for a, b in ((raw_u,d['raw_u']), (raw_d,d['raw_d']),
                         (d['lo_u']+raw_u-cu,d['ps_u']),
                         (d['lo_d']+raw_d-cd,d['ps_d'])):
                np.testing.assert_allclose(a,b,rtol=2e-12,atol=1e-16)
            if np.any(d['event_u'] <= 0) or np.any(np.abs(d['score']) > 1+1e-12):
                raise ValueError('Invalid physical event weights')
            qt_d = []
            for iv in range(2):
                live = np.isfinite(d['qt'][iv])
                hist = np.histogram(d['qt'][iv,live],QT_EDGES,weights=d['event_u'][live])[0]
                np.testing.assert_allclose(hist,d['qt_u'][iv],rtol=2e-12,atol=1e-16)
                qt_d.append(np.histogram(d['qt'][iv,live], QT_EDGES,
                    weights=(d['event_u']*d['score'])[live])[0])
                qhist[iv] += np.histogram(d['qt'][iv,live],QT_EDGES)[0]
            np.testing.assert_allclose(d['qt_u'].sum(axis=1)+d['qt_overflow'],d['dijet_u'],rtol=2e-12,atol=1e-16)
            rows.append(np.r_[d['ps_u'].ravel(),d['ps_d'].ravel(),d['lo_u'],d['lo_d'],d['qt_u'].ravel(),d['dijet_u'],np.asarray(qt_d).ravel()])
            controls.append(np.r_[(d['ps_u']-d['raw_u'])[0],(d['ps_d']-d['raw_d'])[0]])
            errors.append(np.max(d['conservation'][:,:4],axis=0))
            seconds.append(meta['wall_seconds'])
            max_event_weight=max(max_event_weight,float(d['event_u'].max()))
            total_event_weight+=float(d['event_u'].sum())
        if (ib+1) % 10000 == 0:
            print(f'Verified {ib+1}/{nb} blocks', flush=True)
    if len(set(seeds)) != nb:
        raise ValueError('Duplicate block seeds')
    errors = np.max(errors,axis=0)
    if max(errors) > 2e-8:
        raise ValueError('Conservation gate failed')
    data=np.asarray(rows)
    if not np.all(np.isfinite(data)):
        raise ValueError('Nonfinite estimates')
    audit=dict(blocks=nb,events=nb*cfg['events_per_block'],complete_coverage=True,
        validation_only=bool(validation_sample),production_inference_allowed=not validation_sample,
        worker_groups=len(group_paths),
        config_hash=cfg['config_hash'],generation_sources_and_input_hashes_verified=True,
        analysis_source=analysis_sources,
        maximum_relative_conservation_errors=errors.tolist(),duplicate_hard_seeds=0,
        mean_block_seconds=float(np.mean(seconds)),total_worker_seconds=float(np.sum(seconds)),
        maximum_event_weight_fraction=max_event_weight/total_event_weight,
        qt_selected_event_counts=qhist.tolist(),all_tails_retained=True)
    return data,np.asarray(controls),cfg,audit


def metrics(m):
    """Paired metrics; 72 primitives include the signed dijet histogram.

    The first 52 entries retain the historical layout. Accept old arrays
    for comparisons, but only new 72-entry summaries support all panels.
    """
    m=np.asarray(m)
    dimension=len(m)
    if dimension not in (52,72):
        raise ValueError('Expected 52 or 72 primitive estimates')
    eye=np.eye(dimension)
    values={}
    jac={}
    for name, indices in (('denominator',[list(range(5)),list(range(5,10))]),
                           ('numerator',[list(range(10,15)),list(range(15,20))])):
        values[name]=m[indices]
        jac[name]=eye[indices]
    u,d=values['denominator'],values['numerator']
    ju,jd=jac['denominator'],jac['numerator']
    values['ALL']=d/u
    jac['ALL']=jd/u[...,None]-ju*(d/u**2)[...,None]
    for name in ('denominator','numerator','ALL'):
        x,J=values[name],jac[name]
        values[name+'_ratio']=x[1]/x[0]
        jac[name+'_ratio']=J[1]/x[0,:,None]-J[0]*(x[1]/x[0]**2)[:,None]
        values[name+'_difference']=x[1]-x[0]
        jac[name+'_difference']=J[1]-J[0]
    hist=m[30:50].reshape(2,10)
    total=m[50:52]
    jhist=eye[30:50].reshape(2,10,dimension)
    jtotal=eye[50:52]
    values['qt_shape']=hist/total[:,None]
    jac['qt_shape']=jhist/total[:,None,None]-jtotal[:,None,:]*(hist/total[:,None]**2)[...,None]
    reference=values['qt_shape'][0]
    live=reference>0
    safe=np.where(live,reference,1.)
    values['qt_shape_ratio']=np.where(live,values['qt_shape'][1]/safe,np.nan)
    jac['qt_shape_ratio']=jac['qt_shape'][1]/safe[:,None]-jac['qt_shape'][0]*(values['qt_shape'][1]/safe**2)[:,None]
    jac['qt_shape_ratio'][~live]=np.nan
    values['dijet_rate']=total
    jac['dijet_rate']=jtotal
    if dimension == 72:
        signed=m[52:72].reshape(2,10)
        jsigned=eye[52:72].reshape(2,10,dimension)
        factor=GEV2_TO_NB/np.diff(QT_EDGES)
        values['qt_unpolarized']=hist*factor
        jac['qt_unpolarized']=jhist*factor[None,:,None]
        values['qt_polarized']=signed*factor
        jac['qt_polarized']=jsigned*factor[None,:,None]
        safe_hist=np.where(hist>0,hist,np.nan)
        values['qt_ALL']=signed/safe_hist
        jac['qt_ALL']=jsigned/safe_hist[...,None]-jhist*(signed/safe_hist**2)[...,None]
    return values,jac


def describe(data):
    mean=data.mean(axis=0)
    covariance=np.cov(data,rowvar=False,ddof=1)/len(data)
    values,jac=metrics(mean)
    results={}
    for name,value in values.items():
        J=jac[name]
        variance=np.einsum('...i,ij,...j->...',J,covariance,J)
        results[name]=dict(value=value.tolist(),se=np.sqrt(np.maximum(0.,variance)).tolist())
    return results,values,jac,covariance


def analyze(data, controls, cfg, audit, bootstrap=2000):
    n=len(data)
    results,values,jac,covariance=describe(data)
    splits=[]
    for mask in (np.arange(n)<n//2,np.arange(n)%2==0):
        a,va,ja,ca=describe(data[mask])
        b,vb,jb,cb=describe(data[~mask])
        record={}
        for name in ('ALL','ALL_ratio','ALL_difference','numerator_ratio','denominator_ratio','qt_shape_ratio'):
            se=np.hypot(a[name]['se'],b[name]['se'])
            record[name]=np.divide(va[name]-vb[name],se,out=np.full_like(va[name],np.nan),where=se>0).tolist()
        splits.append(record)
    mean=data.mean(axis=0)
    centered=data-mean
    influence=centered@jac['ALL_ratio'].T/n
    fractions=influence**2/np.sum(influence**2,axis=0)
    deleted=np.array([metrics((n*mean-row)/(n-1))[0]['ALL_ratio'] for row in data])
    audit.update(split_pulls=splits,
        maximum_ALL_ratio_block_variance_fraction=np.max(fractions,axis=0).tolist(),
        maximum_ALL_ratio_leave_one_shift_in_se=(np.max(np.abs(deleted-values['ALL_ratio']),axis=0)/np.array(results['ALL_ratio']['se'])).tolist())
    control_mean=controls.mean(axis=0)
    control_se=controls.std(axis=0,ddof=1)/np.sqrt(n)
    audit['controlled_minus_direct_pull']=np.divide(control_mean,control_se,out=np.zeros_like(control_mean),where=control_se>0).tolist()
    raw_data=data.copy()
    raw_data[:,:10]-=np.tile(controls[:,:5],(1,2))
    raw_data[:,10:20]-=np.tile(controls[:,5:10],(1,2))
    raw_results,raw_values,raw_jac,_=describe(raw_data)
    for name in ('ALL','ALL_ratio'):
        results['raw_'+name]=raw_results[name]
    joint=np.concatenate((data,controls),axis=1)
    joint_covariance=np.cov(joint,rowvar=False,ddof=1)/n
    raw_control_jac=-(raw_jac['ALL_ratio'][:,:5]+raw_jac['ALL_ratio'][:,5:10])
    raw_spin_control_jac=-(raw_jac['ALL_ratio'][:,10:15]+raw_jac['ALL_ratio'][:,15:20])
    delta_jac=np.concatenate((jac['ALL_ratio']-raw_jac['ALL_ratio'],
                             -raw_control_jac,-raw_spin_control_jac),axis=1)
    delta=values['ALL_ratio']-raw_values['ALL_ratio']
    delta_se=np.sqrt(np.maximum(0.,np.einsum('bi,ij,bj->b',delta_jac,joint_covariance,delta_jac)))
    results['controlled_minus_raw_ALL_ratio']=dict(value=delta.tolist(),se=delta_se.tolist(),
        pull=np.divide(delta,delta_se,out=np.full_like(delta,np.nan),where=delta_se>0).tolist())
    boot=[]
    rng=np.random.default_rng(781007999)
    for start in range(0,bootstrap,64):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(64,bootstrap-start))/n
        for m in weights@data:
            boot.append(metrics(m)[0]['ALL_ratio'])
    if boot:
        boot=np.asarray(boot)
        audit['bootstrap_replicates']=bootstrap
        audit['ALL_ratio_bootstrap_over_analytic_se']=(boot.std(axis=0,ddof=1)/np.array(results['ALL_ratio']['se'])).tolist()
        audit['ALL_ratio_bootstrap_95_percent_interval']=np.quantile(boot,[.025,.975],axis=0).tolist()
    reference=np.array(results['ALL']['value'])[0]
    reference_se=np.array(results['ALL']['se'])[0]
    audit['ALL_ratio_reference_supported']=(np.abs(reference)>3*reference_se).tolist()
    results.update(pt_edges=PT_EDGES.tolist(),qt_edges=QT_EDGES.tolist(),
                   primitive_mean=data.mean(axis=0).tolist(),primitive_mean_covariance=covariance.tolist(),
                   audit=audit,configuration=cfg)
    return results


def plots(summary, output):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'results/mpl_cache'))
    import matplotlib
    matplotlib.use('pgf')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'text.usetex':True,'font.family':'serif','font.size':10,
                         'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
                         'axes.linewidth':.7,'legend.labelspacing':.25,
                         'xtick.direction':'in','ytick.direction':'in',
                         'xtick.top':True,'ytick.right':True,
                         'axes.grid':True,'grid.alpha':.18,
                         'pgf.texsystem':'pdflatex','pgf.rcfonts':False,
                         'pgf.preamble':r'\usepackage{amsmath}'})
    import subprocess
    def save_figure(fig, stem):
        pdf=output/f'{stem}.pdf'
        fig.savefig(pdf)
        subprocess.run(['pdftoppm','-singlefile','-png','-r','180',str(pdf),str(output/stem)],check=True)
    colors=['#0072B2','#B03A5B']
    labels=['Reference map','Exact global recoil']
    validation_label='Validation sample only. No production inference.\n' if summary['audit']['validation_only'] else ''
    widths=np.diff(PT_EDGES)
    for name,label in (('ALL',r'$A_{LL}$'),('numerator',r'$d\Delta\sigma/dp_T$ [nb/GeV]'),
                       ('denominator',r'$d\sigma/dp_T$ [nb/GeV]')):
        fig,(ax,ratio)=plt.subplots(2,1,figsize=(.70*430.206/72.27,3.6),sharex=True,
                                   gridspec_kw={'height_ratios':[3,1],'hspace':.06})
        y=np.array(summary[name]['value'])
        e=np.array(summary[name]['se'])
        factor=1. if name=='ALL' else GEV2_TO_NB/widths
        for iv in range(2):
            v,s=y[iv]*factor,e[iv]*factor
            ax.stairs(v,PT_EDGES,color=colors[iv],label=labels[iv],lw=2.,baseline=None)
            ax.fill_between(PT_EDGES,np.r_[v-s,(v-s)[-1]],np.r_[v+s,(v+s)[-1]],step='post',color=colors[iv],alpha=.19)
        r=np.array(summary[name+'_ratio']['value'])
        se=np.array(summary[name+'_ratio']['se'])
        support=np.abs(y[0])>3*e[0]
        r=np.where(support,r,np.nan)
        se=np.where(support,se,np.nan)
        ratio.stairs(r,PT_EDGES,color=colors[1],lw=2.,baseline=None)
        ratio.fill_between(PT_EDGES,np.r_[r-se,(r-se)[-1]],np.r_[r+se,(r+se)[-1]],step='post',color=colors[1],alpha=.22)
        ratio.axhline(1,color='.25',lw=1.)
        # Explicit limits avoid the zero sticky edge of a step artist.
        # Include every finite error band and the no-change reference.
        finite=np.isfinite(r)&np.isfinite(se)
        if np.any(finite):
            low=min(1.,float(np.min((r-se)[finite])))
            high=max(1.,float(np.max((r+se)[finite])))
            pad=max(.01,.15*(high-low))
            ratio.set_ylim(low-pad,high+pad)
        if name == 'ALL':
            ratio.set_ylim(.8, 1.2)
            ratio.set_yticks([.8, .9, 1., 1.1, 1.2])
        ratio.set_ylabel('Ratio')
        ratio.set_xlabel(r'Jet $p_T$ [GeV]')
        ax.set_ylabel(label)
        if name in ('denominator','numerator') and np.all(y-e>0):
            ax.set_yscale('log')
        else:
            ax.axhline(0,color='.5',lw=.7)
        ax.legend(loc='best',fontsize=9,frameon=False)
        if validation_label:
            ax.set_title(validation_label,fontsize=8)
        ax.set_xlim(PT_EDGES[0],PT_EDGES[-1])
        fig.subplots_adjust(left=.19,right=.98,bottom=.14,top=.98)
        save_figure(fig, f'recoil_{name}')
        plt.close(fig)

    # A compact comparison figure for the two cross-section components.
    # The two panels share the jet-pT axis; the separate detailed figures
    # above are retained for users who also want their ratio panels.
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.2),
                             sharex='col', gridspec_kw={'wspace': .30, 'hspace': .06,
                                                       'height_ratios': [3, 1]})
    for axis, ratio, name, label in zip(
            axes[0], axes[1],
            ('numerator', 'denominator'),
            (r'$d\Delta\sigma/dp_T$ [nb/GeV]', r'$d\sigma/dp_T$ [nb/GeV]')):
        y=np.array(summary[name]['value'])
        e=np.array(summary[name]['se'])
        factor=GEV2_TO_NB/widths
        for iv in range(2):
            v,s=y[iv]*factor,e[iv]*factor
            axis.stairs(v,PT_EDGES,color=colors[iv],label=labels[iv],lw=2.,baseline=None)
            axis.fill_between(PT_EDGES,np.r_[v-s,(v-s)[-1]],
                              np.r_[v+s,(v+s)[-1]],step='post',
                              color=colors[iv],alpha=.19,linewidth=0)
        axis.set_ylabel(label)
        axis.set_yscale('log')
        axis.set_xlim(PT_EDGES[0],PT_EDGES[-1])
        r=np.array(summary[name+'_ratio']['value'])
        se=np.array(summary[name+'_ratio']['se'])
        support=np.abs(y[0])>3*e[0]
        r=np.where(support,r,np.nan)
        se=np.where(support,se,np.nan)
        ratio.stairs(r,PT_EDGES,color=colors[1],lw=2.,baseline=None)
        ratio.fill_between(PT_EDGES,np.r_[r-se,(r-se)[-1]],
                           np.r_[r+se,(r+se)[-1]],step='post',color=colors[1],alpha=.22)
        ratio.axhline(1,color='.25',lw=1.)
        finite=np.isfinite(r)&np.isfinite(se)
        if np.any(finite):
            low=min(1.,float(np.min((r-se)[finite])))
            high=max(1.,float(np.max((r+se)[finite])))
            pad=max(.01,.15*(high-low))
            ratio.set_ylim(low-pad,high+pad)
        ratio.set_ylabel('Ratio')
        ratio.set_xlabel(r'Jet $p_T$ [GeV]')
    axes[0,0].legend(loc='upper right',fontsize=9,frameon=False)
    fig.subplots_adjust(left=.10,right=.98,bottom=.13,top=.98)
    save_figure(fig, 'recoil_numerator_denominator')
    plt.close(fig)

    # Match the ordering-comparison figure and keep the uncertainty bands
    # visible in the exported recoil plot.
    fig,(ax,ratio)=plt.subplots(2,1,figsize=(.70*430.206/72.27,3.6),sharex=True,
                                 gridspec_kw={'height_ratios':[3,1]},
                                 constrained_layout=True)
    edges=QT_EDGES[:7]
    widths=np.diff(edges)
    dijet_colors=['#0072B2','#B03A5B']
    dijet_labels=['Reference map','Exact global recoil']
    for iv in range(2):
        v=np.array(summary['qt_shape']['value'])[iv,:6]/widths
        se=np.array(summary['qt_shape']['se'])[iv,:6]/widths
        ax.stairs(v,edges,color=dijet_colors[iv],lw=1.8,
                  label=dijet_labels[iv],baseline=None)
        ax.fill_between(edges,np.r_[v-se,(v-se)[-1]],
                        np.r_[v+se,(v+se)[-1]],step='post',
                        color=dijet_colors[iv],alpha=.30,linewidth=0,
                        zorder=1)
    r=np.array(summary['qt_shape_ratio']['value'],dtype=float)[:6]
    se=np.array(summary['qt_shape_ratio']['se'],dtype=float)[:6]
    ratio.stairs(r,edges,color=dijet_colors[1],lw=1.8,baseline=None)
    ratio.fill_between(edges,np.r_[r-se,(r-se)[-1]],
                       np.r_[r+se,(r+se)[-1]],step='post',
                       color=dijet_colors[1],alpha=.30,linewidth=0,
                       zorder=1)
    ratio.axhline(1,color='black',lw=.7)
    finite=np.isfinite(r)&np.isfinite(se)
    if np.any(finite):
        low=min(1.,float(np.min((r-se)[finite])))
        high=max(1.,float(np.max((r+se)[finite])))
        pad=max(.05,.10*(high-low))
        ratio.set_ylim(low-pad,high+pad)
    ax.set_ylabel(r'$(1/\sigma_{jj})\,d\sigma_{jj}/dq_T$ [GeV$^{-1}$]')
    ratio.set_ylabel('Ratio')
    ratio.set_xlabel(r'Dijet $q_T$ [GeV]')
    ax.legend(loc='upper right',bbox_to_anchor=(.98,.85),fontsize=8,
              frameon=False)
    ax.text(.98,.95,r'$p_{T,1}>12$ GeV, $p_{T,2}>8$ GeV',
            transform=ax.transAxes,ha='right',va='top',fontsize=8)
    for axis in (ax,ratio):
        axis.grid(alpha=.2)
    save_figure(fig, 'recoil_dijet_qt')
    plt.close(fig)

    if 'qt_ALL' not in summary:
        raise ValueError('Saved summary predates signed dijet spectra. Run full analysis without --summary-only.')
    fig, axes=plt.subplots(1,3,figsize=(8.4,3.6))
    dijet_colors=['#126E82','#B03A5B']
    dijet_labels=['Reference map','Exact recoil']
    names=('qt_unpolarized','qt_polarized','qt_ALL')
    ylabels=(r'$d\sigma/dq_T$ [nb/GeV]',
             r'$d\Delta\sigma/dq_T$ [nb/GeV]',r'$A_{LL}$')
    for ax,name,label in zip(axes,names,ylabels):
        for iv in range(2):
            v=np.asarray(summary[name]['value'],float)[iv,:6]
            se=np.asarray(summary[name]['se'],float)[iv,:6]
            ax.fill_between(edges,np.r_[v-se,(v-se)[-1]],
                            np.r_[v+se,(v+se)[-1]],step='post',
                            color=dijet_colors[iv],alpha=.18,linewidth=0)
            ax.stairs(v,edges,color=dijet_colors[iv],lw=1.3,
                      label=dijet_labels[iv],baseline=None)
        ax.set(xlim=(0,8),xlabel=r'$q_T$ [GeV]',ylabel=label)
        ax.set_xticks([0,2,4,6,8])
        ax.grid(False)
        ax.grid(axis='y',alpha=.15,linewidth=.5)
    axes[0].set_ylim(0,280)
    axes[1].set_ylim(0,2.2)
    axes[1].set_yticks([0,.5,1,1.5,2])
    axes[2].set_ylim(0,.0165)
    axes[2].set_yticks([0,.005,.010,.015])
    axes[0].legend(frameon=False,loc='upper right',fontsize=9)
    if validation_label:
        axes[0].set_title(validation_label,fontsize=8)
    fig.subplots_adjust(left=.075,right=.985,bottom=.18,top=.98,wspace=.57)
    save_figure(fig,'recoil_dijet_qt_three_panel')
    plt.close(fig)
    np.savez_compressed(output/'recoil_dijet_qt_three_panel.npz',edges=QT_EDGES,
        central=np.asarray([summary[name]['value'] for name in names],float),
        se=np.asarray([summary[name]['se'] for name in names],float))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--summary-only',action='store_true',
                        help='Regenerate plots from an existing analysis/summary.json')
    parser.add_argument('--validation-sample',action='store_true',
                        help='Label this complete small campaign as validation (coverage checks remain mandatory)')
    args=parser.parse_args()
    output=args.output or Path(__file__).resolve().parent/'results'
    data_output=args.directory/'analysis'
    if args.summary_only:
        summary_path = args.directory/'analysis'/'summary.json'
        if not summary_path.exists():
            raise FileNotFoundError(f'No saved summary found at {summary_path}')
        summary = json.loads(summary_path.read_text())
        output.mkdir(parents=True,exist_ok=True)
        plots(summary,output)
        print(f'Regenerated plots from {summary_path}')
        return
    data,controls,cfg,audit=load(args.directory,args.validation_sample)
    output.mkdir(parents=True,exist_ok=True)
    result=analyze(data,controls,cfg,audit,args.bootstrap)
    def clean(value):
        if isinstance(value,dict):
            return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):
            return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):
            return None
        return value
    result=clean(result)
    data_output.mkdir(parents=True,exist_ok=True)
    with (data_output/'summary.json').open('w') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    np.savez_compressed(data_output/'block_estimates.npz',data=data,controls=controls)
    plots(result,output)
    print(json.dumps(dict(ALL_ratio=result['ALL_ratio'],audit=result['audit']),indent=2))


if __name__=='__main__':
    main()
