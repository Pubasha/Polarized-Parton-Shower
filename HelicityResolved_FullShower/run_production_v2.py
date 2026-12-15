#!/usr/bin/env python3
"""Checkpointed marginal-only production with fine theory bins (schema v2)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import resource
import time
import os

import numpy as np

from event_weights import helicity_averaged_hard_weights, marginalized_beam_weights
from azimuth_average import cluster_global_isr_rotations
from event_generator import HelicityResolvedPPGenerator
from fsr import FinalStateShower
from hard_process import AllChannelHardSampler, enumerate_channels
from isr import ContinuousBackwardISR
from pdf_table_cache import cache_grid,load as load_pdf
from variable_pdf_evolution import PIDS5


HERE = Path(__file__).resolve().parent
REGIONS = ("inclusive", "central", "outer")
STRATA = np.asarray((3., 4., 5., 6.5, 8., 10., 12., 15., 19., 24., 30., 38., 50., 70., 101.))

def region_indices(eta):
    value = abs(float(eta)); result = []
    if value < 1.: result.append(0)
    if value < .5: result.append(1)
    elif value < 1.: result.append(2)
    return result


def physics_provenance(cache, args):
    physics = ("kernels.py", "hard_amplitudes.py", "hard_process.py",
               "variable_pdf_evolution.py", "continuous_backward_rates.py", "isr.py", "fsr.py",
               "shower_kinematics.py", "event_generator.py", "jet_clustering.py")
    estimator = ("event_weights.py", "run_production_v2.py")
    def digest(names):
        h = hashlib.sha256()
        for name in names: h.update(name.encode() + b"\0" + (HERE / name).read_bytes() + b"\0")
        return h.hexdigest()
    with np.load(cache,allow_pickle=False) as cached:
        cache_metadata=json.loads(str(cached['metadata']))
    cache_signature=cache_metadata['signature']
    payload = {
        "physics_source_sha256": digest(physics),
        "estimator_source_sha256": digest(estimator),
        "boundary_filename": cache_signature.get('boundary_filename','boundary_bdssv24_msht20_q0.npz'),
        "boundary_sha256": cache_signature["boundary_sha256"],
        "pdf_cache_sha256": hashlib.sha256(Path(cache).read_bytes()).hexdigest(),
        "pdf_grid": [args.nx, args.nz, args.nt], "isr_nz": args.isr_nz,
        "sqrt_s_GeV": 200., "hard_ptmin_GeV": 3., "jet_ptmin_GeV": 5.,
        "jet_radius": .6, "fsr_zmin": .03, "isr_epsilon": 1e-5,
        "kinematics": "leading-power spherical-FSR beam-lightcone-ISR; no recoil",
        "hard_channels": "complete five-flavor massless QCD 2to2",
        "proposal": "equal (++,+-) hard mixture; equal populated Born-pT strata",
        "normalization": "candidate Born sums plus mixture-integral times event correction mean",
        "events_per_shard": args.events_per_shard,
        "candidates_per_shard": args.candidates_per_shard,
    }
    payload.update(
        isr_mark_law="positive-piecewise-linear-logit-density-v1",
        isr_mark_measure="d_logit_z",
        isr_mark_interpolation="linear positive density in logit(z), linear in PDF evolution time",
        continuous_isr_sources={
            name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
            for name in ("run_production_v2.py", "continuous_backward_rates.py")
        },
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return payload, hashlib.sha256(encoded).hexdigest()


COARSE_EDGES = np.asarray((5.,6.5,8.,10.,12.,15.,19.,24.,30.,38.,50.,70.,101.))
FINE_EDGES = np.unique(np.r_[np.arange(5.,21.,1.), np.arange(22.,40.,2.), COARSE_EDGES])
SCHEMA_VERSION = 2
SCHEMA_MINOR = 2


def linear_asymmetry_influence(full_beam_yield,event_beam_yield):
    """First-order event influence on (Y++-Y+-)/(Y+++Y+-)."""
    y=np.asarray(full_beam_yield,float);dy=np.asarray(event_beam_yield,float)
    if y.shape!=(2,) or dy.shape!=(2,):raise ValueError("beam yields must have shape (2,)")
    D=float(y.sum())
    if not np.isfinite(D) or D<=0:return 0.
    A=float((y[0]-y[1])/D)
    return float(((1-A)*dy[0]-(1+A)*dy[1])/D)


def counts(jets, edges):
    out=np.zeros((len(REGIONS),len(edges)-1))
    for jet in jets:
        pt=jet["pt"] if isinstance(jet,dict) else jet.pt
        eta=jet["eta"] if isinstance(jet,dict) else jet.eta
        ib=int(np.searchsorted(edges,float(pt),side="right")-1)
        if 0<=ib<len(edges)-1:
            for ir in region_indices(eta):out[ir,ib]+=1.
    return out


def born_counts(event, edges):
    out=np.zeros((len(REGIONS),len(edges)-1));ib=int(np.searchsorted(edges,event.q,side="right")-1)
    if 0<=ib<len(edges)-1:
        for eta in (event.y3,event.y4):
            for ir in region_indices(eta):out[ir,ib]+=1.
    return out


def candidate_born(hard, edges):
    kin=hard.last_candidate_kinematics;pp=hard.last_candidate_integrand_by_beam["pp"]
    pm=hard.last_candidate_integrand_by_beam["pm"]
    out=np.zeros((2,len(REGIONS),len(edges)-1));ib=np.searchsorted(edges,kin["pt"],side="right")-1
    for eta in (kin["y3"],kin["y4"]):
        a=np.abs(eta)
        for ir,mask in enumerate((a<1.,a<.5,(a>=.5)&(a<1.))):
            valid=mask&(ib>=0)&(ib<len(edges)-1)
            np.add.at(out[0,ir],ib[valid],pp[valid]);np.add.at(out[1,ir],ib[valid],pm[valid])
    labels=sorted(hard.last_candidate_channel_integrands_by_beam["pp"])
    by_process=np.zeros((len(labels),2,len(REGIONS),len(edges)-1))
    accepted=np.asarray(kin["accepted_jets"],float)
    for ip,label in enumerate(labels):
        for ih,beam in enumerate(("pp","pm")):
            raw=hard.last_candidate_channel_integrands_by_beam[beam][label]
            event_integrand=np.divide(raw,accepted,out=np.zeros_like(raw),where=accepted>0)
            for eta in (kin["y3"],kin["y4"]):
                aa=np.abs(eta)
                for ir,mask in enumerate((aa<1.,aa<.5,(aa>=.5)&(aa<1.))):
                    valid=mask&(ib>=0)&(ib<len(edges)-1)
                    np.add.at(by_process[ip,ih,ir],ib[valid],event_integrand[valid])
    return out,float(np.sum(.5*(pp+pm))),labels,by_process


def source_digest(names):
    here=Path(__file__).resolve().parent;h=hashlib.sha256()
    for name in names:h.update(name.encode()+b"\0"+(here/name).read_bytes()+b"\0")
    return h.hexdigest()


def run_one(pdf,channels,shard,args,provenance,config_hash):
    seed=int(args.seed_base+100003*shard)
    phase_wall={};phase_cpu={}
    w0=time.perf_counter();c0=time.process_time()
    hard=AllChannelHardSampler(pdf,seed=seed,ymax=1.,ptmin=3.,channels=channels)
    events,importance,_=hard.sample_mixture(args.events_per_shard,candidates=args.candidates_per_shard,
                                            strata_edges=STRATA,
                                            strata_fractions=getattr(args,"strata_fraction_values",None))
    born,mixture,process_labels,process_born=candidate_born(hard,FINE_EDGES)
    phase_wall["hard_candidate_and_selection"]=time.perf_counter()-w0
    phase_cpu["hard_candidate_and_selection"]=time.process_time()-c0
    isr=ContinuousBackwardISR(pdf,nz=args.isr_nz,seed=seed+1)
    fsr=FinalStateShower(pdf,zmin=.03,nf=None,seed=seed+2)
    fsr_isr=FinalStateShower(pdf,zmin=.03,nf=None,seed=seed+3)
    generator=HelicityResolvedPPGenerator(hard,isr,fsr,fsr_isr)
    beam_rng=np.random.default_rng(seed+4)
    azimuth_samples=int(getattr(args,"azimuth_samples",0))
    azimuth_rng=np.random.default_rng(seed+5)
    shape=(2,len(REGIONS),len(FINE_EDGES)-1)
    hard_sum=np.zeros(shape);isr_sum=np.zeros(shape);control_isr_sum=np.zeros(shape);strata_sum=np.zeros((len(STRATA)-1,2,*shape))
    process_corrections=np.zeros((len(process_labels),2,*shape));process_index={v:i for i,v in enumerate(process_labels)}
    jet_counts=np.zeros((2,len(REGIONS),len(FINE_EDGES)-1),float)
    top=[];per_bin_records=[];balance=0.;failures=0
    rotation_wall=0.;rotation_cpu=0.
    w0=time.perf_counter();c0=time.process_time()
    for index,event in enumerate(events):
        wpp=float(importance["pp"][index]);wpm=float(importance["pm"][index]);total=wpp+wpm
        proposal=1 if beam_rng.random()<wpp/total else -1
        try:
            record=generator.shower_hard_event(replace(event,beam_helicities=(1,proposal)),
                                               include_hard_fsr_jets=True)
            Wpp,Wpm=marginalized_beam_weights(event,record,pdf,isr,total)
        except Exception:
            failures+=1;raise
        averaged=helicity_averaged_hard_weights(event,pdf,wpp,wpm)
        b=born_counts(event,FINE_EDGES);f=counts(record["hard_fsr_jets"],FINE_EDGES)
        control_j=counts(record["jets"],FINE_EDGES)
        if azimuth_samples:
            rw=time.perf_counter();rc=time.process_time();offset=float(azimuth_rng.random())
            rotated=cluster_global_isr_rotations(record,offset,azimuth_samples,R=.6)
            j=np.mean([counts(jets,FINE_EDGES) for jets in rotated],axis=0)
            rotation_wall+=time.perf_counter()-rw;rotation_cpu+=time.process_time()-rc
        else:j=control_j
        migration=j-f;control_migration=control_j-f
        hc=np.stack((averaged[0]*(f-b),averaged[1]*(f-b)))
        ic=np.stack((Wpp*migration,Wpm*migration));control_ic=np.stack((Wpp*control_migration,Wpm*control_migration))
        hard_sum+=hc;isr_sum+=ic;control_isr_sum+=control_ic
        s=int(np.clip(np.searchsorted(STRATA,event.q,side="right")-1,0,len(STRATA)-2))
        strata_sum[s,0]+=hc;strata_sum[s,1]+=ic
        process_corrections[process_index[event.process],0]+=hc
        process_corrections[process_index[event.process],1]+=ic
        jet_counts[0]+=f;jet_counts[1]+=j
        residual=abs(Wpp+Wpm-total)/total;balance=max(balance,residual)
        score=float(np.linalg.norm(ic.ravel())**2)
        top.append((score,index,float(event.q),int(event.pid1),int(event.pid2),
                    len(record["isr"][0]["vertices"]),len(record["isr"][1]["vertices"]),Wpp,Wpm))
        correction=hc+ic
        for ir in range(len(REGIONS)):
            for ib in range(len(FINE_EDGES)-1):
                bin_score=float(np.max(np.abs(correction[:,ir,ib])))
                if bin_score:
                    per_bin_records.append((ir,ib,index,float(event.q),int(event.pid1),int(event.pid2),
                        len(record["isr"][0]["vertices"]),len(record["isr"][1]["vertices"]),Wpp,Wpm,
                        float(correction[0,ir,ib]),float(correction[1,ir,ib])))
    phase_wall["shower_marginal_and_accumulation"]=time.perf_counter()-w0
    phase_cpu["shower_marginal_and_accumulation"]=time.process_time()-c0
    phase_wall["azimuth_reclustering_subset"]=rotation_wall
    phase_cpu["azimuth_reclustering_subset"]=rotation_cpu
    components=np.stack((born,mixture*hard_sum/args.events_per_shard,
                         mixture*isr_sum/args.events_per_shard))
    ordinary_control_components=np.stack((born,mixture*hard_sum/args.events_per_shard,
                         mixture*control_isr_sum/args.events_per_shard))
    top=sorted(top,reverse=True)[:min(16,len(top))]
    selected=[]
    for ir in range(len(REGIONS)):
        for ib in range(len(FINE_EDGES)-1):
            rows=[]
            full_y=components[:, :, ir, ib].sum(axis=0);D=float(full_y.sum())
            for r in per_bin_records:
                if r[0]!=ir or r[1]!=ib:continue
                cpp=mixture*r[-2]/args.events_per_shard;cpm=mixture*r[-1]/args.events_per_shard
                influence=linear_asymmetry_influence(full_y,np.asarray((cpp,cpm)))
                rows.append((ir,ib,abs(influence),*r[2:]))
            selected.extend(sorted(rows,key=lambda r:r[2],reverse=True)[:4])
    return {"components":components,"candidate_mixture_sum":mixture,
            "ordinary_control_components":ordinary_control_components,
            "strata_sum":mixture*strata_sum/args.events_per_shard,
            "process_labels":np.asarray(process_labels),"process_born":process_born,
            "process_corrections":mixture*process_corrections/args.events_per_shard,
            "jet_counts":jet_counts,"top_records":np.asarray(top,float).reshape(-1,9),
            "top_bin_records":np.asarray(selected,float).reshape(-1,13),
            "max_balance_residual":balance,"failure_count":failures,"seed":seed,
            "phase_wall_seconds":phase_wall,"phase_process_cpu_seconds":phase_cpu,
            "configuration":provenance,"configuration_sha256":config_hash}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--pdf-cache",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True);ap.add_argument("--shard-start",type=int,default=0)
    ap.add_argument("--shards",type=int,default=1);ap.add_argument("--events-per-shard",type=int,default=1000)
    ap.add_argument("--slurm-ranked",action="store_true",
                    help="offset each worker by SLURM_PROCID * --shards")
    ap.add_argument("--rank-stride",type=int,default=None,
                    help="optional SLURM_PROCID stride (default: --shards)")
    ap.add_argument("--candidates-per-shard",type=int,default=20000);ap.add_argument("--seed-base",type=int,default=930270000)
    ap.add_argument("--resume",action="store_true",
                    help="skip completed batches only after checking their configuration, seed and contents")
    ap.add_argument("--nx",type=int);ap.add_argument("--nz",type=int)
    ap.add_argument("--nt",type=int);ap.add_argument("--isr-nz",type=int,default=96)
    ap.add_argument("--azimuth-samples",type=int,default=0,
                    help="0 keeps the ordinary event; positive M uses randomized M-angle ISR averaging")
    ap.add_argument("--strata-fractions",type=Path,help="JSON array of frozen Born-pT allocation fractions")
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.events_per_shard < len(STRATA)-1:
        raise ValueError("use at least 14 events per batch to retain support in every hard-pT stratum")
    if args.shards < 1 or args.shard_start < 0 or args.azimuth_samples < 0:
        raise ValueError("invalid batch range or azimuth sample count")
    stored_grid=cache_grid(args.pdf_cache)
    requested=(args.nx,args.nz,args.nt)
    if all(v is None for v in requested):args.nx,args.nz,args.nt=stored_grid
    elif any(v is None for v in requested) or tuple(requested)!=stored_grid:
        raise ValueError(f'--nx/--nz/--nt must match cache grid {stored_grid}')
    args.strata_fraction_values=(None if args.strata_fractions is None else
                                 np.asarray(json.loads(args.strata_fractions.read_text()),float))
    if args.candidates_per_shard<max(1000,20*args.events_per_shard):raise ValueError("too few candidates")
    cache_wall=time.perf_counter();cache_cpu=time.process_time()
    pdf=load_pdf(args.pdf_cache,nx=args.nx,nz=args.nz,nt=args.nt)
    cache_wall=time.perf_counter()-cache_wall;cache_cpu=time.process_time()-cache_cpu
    channels=enumerate_channels(tuple(pid for pid in PIDS5 if pid!=21))
    provenance,config_hash=physics_provenance(args.pdf_cache,args)
    provenance=dict(provenance,schema_version=SCHEMA_VERSION,
                    fine_bin_edges_GeV=FINE_EDGES.tolist(),coarse_bin_edges_GeV=COARSE_EDGES.tolist(),
                    estimator=("hidden-helicity-marginalized-only" if args.azimuth_samples==0 else
                               f"hidden-helicity-marginalized-global-azimuth-M{args.azimuth_samples}"),
                    azimuth_samples=args.azimuth_samples,
                    strata_allocation=("equal" if args.strata_fraction_values is None else args.strata_fraction_values.tolist()),
                    source_sha256=source_digest(("run_production_v2.py","event_weights.py","azimuth_average.py",
                                                 "hard_amplitudes.py","hard_process.py","event_generator.py",
                                                 "isr.py","fsr.py","shower_kinematics.py","jet_clustering.py",
                                                 "continuous_backward_rates.py","kernels.py")),
                    seed_namespace={"hard":0,"isr":1,"hard_fsr":2,"sister_fsr":3,"beam_label":4,
                                    "global_azimuth_offset":5})
    config_hash=hashlib.sha256(json.dumps(provenance,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    worker_rank=int(os.environ.get("SLURM_PROCID","0")) if args.slurm_ranked else 0
    stride=args.shards if args.rank_stride is None else args.rank_stride
    first=args.shard_start+worker_rank*stride
    for shard in range(first,first+args.shards):
        target=args.output/f"shard_{shard:07d}.npz"
        if target.exists():
            if not args.resume:raise FileExistsError(target)
            # Never silently reuse an old run or a damaged/partial batch.
            with np.load(target,allow_pickle=False) as saved:
                meta=json.loads(str(saved['metadata']))
                expected_seed=int(args.seed_base+100003*shard)
                if (meta['configuration_sha256']!=config_hash or
                    meta['configuration']!=provenance or meta['shard_id']!=shard or
                    meta['seed']!=expected_seed or meta['events']!=args.events_per_shard or
                    meta['candidates']!=args.candidates_per_shard):
                    raise ValueError(f"existing batch belongs to a different run: {target}")
                values=saved['components']
                balance=float(saved['max_balance_residual'])
                mixture=float(saved['candidate_mixture_sum'])
                if (values.shape!=(3,2,len(REGIONS),len(FINE_EDGES)-1) or
                    not np.all(np.isfinite(values)) or int(saved['failure_count'])!=0 or
                    not np.isfinite(balance) or balance>5e-13 or
                    not np.isfinite(mixture) or mixture<=0):
                    raise ValueError(f"existing batch failed validation: {target}")
                np.testing.assert_array_equal(saved['fine_bin_edges_GeV'],FINE_EDGES)
                np.testing.assert_array_equal(saved['coarse_bin_edges_GeV'],COARSE_EDGES)
            print(json.dumps({"shard":shard,"status":"verified existing batch"}),flush=True)
            continue
        started_wall=time.perf_counter();started_cpu=time.process_time()
        result=run_one(pdf,channels,shard,args,provenance,config_hash)
        metadata={"schema_version":SCHEMA_VERSION,"schema_minor":SCHEMA_MINOR,"shard_id":shard,"seed":result["seed"],
                  "events":args.events_per_shard,"candidates":args.candidates_per_shard,
                  "configuration":provenance,"configuration_sha256":config_hash,
                  "axes":{"component":["Born","hard_FSR_correction","ISR_addition"],
                          "beam":["++","+-"],"region":list(REGIONS)},
                  "timing":{"worker_cache_load_wall_seconds":cache_wall,
                            "worker_cache_load_process_cpu_seconds":cache_cpu,
                            "shard_wall_seconds":time.perf_counter()-started_wall,
                            "shard_process_cpu_seconds":time.process_time()-started_cpu,
                            "phases_wall_seconds":result["phase_wall_seconds"],
                            "phases_process_cpu_seconds":result["phase_process_cpu_seconds"]},
                  "peak_rss_native_units":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "resampling_unit":"independent candidate-pool-plus-shower shard"}
        temporary=target.with_suffix(".tmp.npz");out0=time.perf_counter();cpu0=time.process_time()
        np.savez_compressed(temporary,fine_bin_edges_GeV=FINE_EDGES,coarse_bin_edges_GeV=COARSE_EDGES,
            regions=np.asarray(REGIONS),components=result["components"],
            ordinary_control_components=result["ordinary_control_components"],
            candidate_mixture_sum=np.asarray(result["candidate_mixture_sum"]),
            born_pt_strata_edges_GeV=STRATA,strata_corrections=result["strata_sum"],
            process_labels=result["process_labels"],process_candidate_born_sum=result["process_born"],
            process_corrections=result["process_corrections"],
            jet_counts=result["jet_counts"],top_record_columns=np.asarray(("score","event_index","born_pt",
            "pid1","pid2","isr_vertices_beam1","isr_vertices_beam2","Wpp","Wpm")),
            top_records=result["top_records"],max_balance_residual=np.asarray(result["max_balance_residual"]),
            top_bin_record_columns=np.asarray(("region_index","fine_bin_index","abs_linear_ratio_influence",
            "event_index","born_pt","pid1","pid2","isr_vertices_beam1","isr_vertices_beam2","Wpp","Wpm",
            "correction_pp","correction_pm")),top_bin_records=result["top_bin_records"],
            failure_count=np.asarray(result["failure_count"]),metadata=np.asarray(json.dumps(metadata)))
        temporary.replace(target)
        output_wall=time.perf_counter()-out0;output_cpu=time.process_time()-cpu0
        sidecar={"schema_version":SCHEMA_VERSION,"schema_minor":SCHEMA_MINOR,"shard_id":shard,
                 "configuration_sha256":config_hash,
                 "output_compression_wall_seconds":output_wall,
                 "output_compression_process_cpu_seconds":output_cpu,
                 "npz_size_bytes":target.stat().st_size}
        side_target=target.with_suffix(".runtime.json");side_tmp=target.with_suffix(".runtime.tmp")
        side_tmp.write_text(json.dumps(sidecar,sort_keys=True)+"\n");side_tmp.replace(side_target)
        print(json.dumps({"shard":shard,"path":str(target),"wall_seconds":metadata["timing"]["shard_wall_seconds"],
                          "process_cpu_seconds":metadata["timing"]["shard_process_cpu_seconds"],
                          "output_wall_seconds":output_wall,
                          "output_process_cpu_seconds":output_cpu}),flush=True)


if __name__=="__main__":main()
