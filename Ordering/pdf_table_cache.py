"""Portable positive-table cache for repeated production; no pickled code.

Building the same sparse matrix exponential on every CPU rank wastes memory
bandwidth. Build once inside the allocation and load the resulting arrays.
The source digest and grid are checked; no approximate fit to the table is
made. This cache intentionally omits sparse operators, so independent forward
validation still constructs them from the kernels rather than this cache.
"""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from variable_pdf_evolution import (DEFAULT_BOUNDARY,build_variable_pdf_table,
                                    VariableFlavorHelicityPDFTable)


def cache_metadata(path):
    with np.load(path,allow_pickle=False) as data:
        return json.loads(str(data['metadata']))


def cache_grid(path):
    return tuple(int(v) for v in cache_metadata(path)['signature']['pdf_grid'])


def signature(nx,nz,nt,boundary_path=DEFAULT_BOUNDARY):
    root=Path(__file__).resolve().parent
    boundary_path=Path(boundary_path)
    digest=hashlib.sha256()
    for name in ('kernels.py','variable_pdf_evolution.py'):
        digest.update(name.encode()+b'\0'+(root/name).read_bytes()+b'\0')
    return dict(table_source_sha256=digest.hexdigest(),pdf_grid=[nx,nz,nt],schema=3,
        boundary_filename=boundary_path.name,
        boundary_sha256=hashlib.sha256(boundary_path.read_bytes()).hexdigest())


def load(path,*,nx=None,nz=None,nt=None,boundary_path=None):
    with np.load(path,allow_pickle=False) as d:
        meta=json.loads(str(d['metadata']))
        stored=meta['signature']
        actual_grid=tuple(int(v) for v in stored['pdf_grid'])
        requested=(nx,nz,nt)
        if any(value is not None for value in requested):
            if any(value is None for value in requested) or tuple(map(int,requested))!=actual_grid:
                raise ValueError(f'PDF cache grid mismatch: requested {requested}, stored {actual_grid}')
        nx,nz,nt=actual_grid
        if stored.get('schema')==2:
            legacy=(Path(__file__).resolve().parent/'data'/'input'/
                    'boundary_bdssv24_msht20_q0.npz')
            expected_legacy={
                'table_source_sha256':'6a05676ad3eb1ef44883f74a6d413e6d5b5a1fd1757050f757776f07de022177',
                'pdf_grid':[nx,nz,nt], 'schema':2,
                'boundary_sha256':hashlib.sha256(legacy.read_bytes()).hexdigest(),
            }
            if stored!=expected_legacy:
                raise ValueError('legacy PDF cache source/input/grid mismatch')
        else:
            if boundary_path is None:
                boundary_path=(Path(__file__).resolve().parent/'data'/'input'/
                               stored['boundary_filename'])
            expected = signature(nx,nz,nt,boundary_path)
            # Explicit compatibility for the helper-only consolidation. Keep
            # the original cache metadata and boundary/grid checks intact.
            legacy = dict(expected)
            legacy['table_source_sha256'] = '9e271e59e33039e15d39ff0c451fa9c4c93ab74c35edf8ebdb0807326c689951'
            merged_source = 'ef91fb198859136325ef44ed51fd02a0fcd4780d851f3758199d3e8a4eeabb55'
            compatible = expected['table_source_sha256'] == merged_source and stored == legacy
            if stored != expected and not compatible:
                raise ValueError('PDF cache source/input/grid mismatch')
        table=VariableFlavorHelicityPDFTable(d['edges'].copy(),d['times'].copy(),d['qgrid'].copy(),
            d['masses'].copy(),meta['q0'],meta['alpha0'],tuple(map(tuple,meta['states'])),{},
            {nf:d[f'exit_{nf}'].copy() for nf in (3,4,5)},
            {int(k):v for k,v in meta['threshold_q'].items()},meta['segment_info'])
    if table.masses.min()<0:raise ValueError('negative cached table')
    np.testing.assert_allclose(table.masses.sum(axis=1),table.masses[0].sum(),rtol=5e-11)
    return table


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--nx',type=int,default=361)
    ap.add_argument('--nz',type=int,default=384);ap.add_argument('--nt',type=int,default=513)
    ap.add_argument('--boundary',type=Path,default=DEFAULT_BOUNDARY)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():load(a.output,nx=a.nx,nz=a.nz,nt=a.nt,boundary_path=a.boundary);print('verified existing cache');return
    pdf=build_variable_pdf_table(nx=a.nx,nz=a.nz,nt=a.nt,boundary_path=a.boundary)
    meta=dict(signature=signature(a.nx,a.nz,a.nt,a.boundary),q0=pdf.q0,alpha0=pdf.alpha0,
        states=pdf.states,threshold_q=pdf.threshold_q,segment_info=pdf.segment_info)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.output.with_suffix('.partial.npz')
    np.savez(temporary,edges=pdf.edges,times=pdf.times,qgrid=pdf.qgrid,masses=pdf.masses,
        metadata=np.array(json.dumps(meta)),**{f'exit_{nf}':pdf.exit_rates[nf] for nf in (3,4,5)})
    temporary.replace(a.output)
    restored=load(a.output,nx=a.nx,nz=a.nz,nt=a.nt,boundary_path=a.boundary)
    np.testing.assert_array_equal(restored._rho_grid,pdf._rho_grid)
    print(f'Wrote exact table cache: {a.output}',flush=True)


if __name__=='__main__':main()
