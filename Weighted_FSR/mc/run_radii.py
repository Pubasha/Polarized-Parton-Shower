"""Generate target-clock spectra at the historical radii and event counts."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from main_jet_func import build_mc, build_jetfunc

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data/radii')
    parser.add_argument('--batch-size',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=2026123002)
    args=parser.parse_args()
    if args.batch_size<=0: parser.error('batch size must be positive')
    settings=json.loads((ROOT/'mc/radii_settings.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=dict(clock='polarized_target_S',Q=91.2,seed=args.seed,batch_size=args.batch_size,
                  source_sha256={f:hashlib.sha256((ROOT/'mc'/f).read_bytes()).hexdigest()
                    for f in ('shower.py','params.py','Gluonic_alphaS_MC.py','main_jet_func.py','run_radii.py')},records=[])
    for ir,radius in enumerate((.8,.6,.2)):
        for initial,parent in (('u',1),('g',0)):
            total=settings['counts'][f'{initial}_R{radius:.1f}']
            edges=np.asarray(settings['edges'][f'{initial}_R{radius:.1f}'])
            for batch,start in enumerate(range(0,total,args.batch_size)):
                build_mc().run_mc1(dict(Q=91.2,QR=91.2*radius,ParentParton=parent,
                    nevents=min(args.batch_size,total-start),
                    seed=args.seed+ir*100000+parent*10000+batch,
                    path=args.output/'mc',edges=edges))
            build_jetfunc().get_spectrum(dict(path_mc=args.output/'mc',path_jet=args.output/'jet',
                Q=91.2,QR=91.2*radius,pp=parent))
            manifest['records'].append(dict(initial=initial,radius=radius,weighted_events=total))
            (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Completed all six target-clock samples:',args.output)

if __name__=='__main__':main()
