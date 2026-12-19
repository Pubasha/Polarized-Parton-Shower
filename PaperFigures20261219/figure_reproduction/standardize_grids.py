"""Apply faint horizontal grids to frozen vector plots without rerunning physics.

The input PDFs are frozen before this presentation-only pass. Curves, bands,
points, error bars, reference lines and text remain unchanged. Only existing
grid strokes are suppressed, and replacement grids are inserted immediately
after the white axes backgrounds, behind the numerical artwork.
"""
import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pdfplumber
import pypdf.generic._base as pdf_base
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject, ContentStream, DictionaryObject,
                          FloatObject, NameObject, NumberObject)

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / 'grid_inputs/manifest.json'
TOL = .025
# Preserve parsed numerical coordinates and colors on serialization.
pdf_base.FLOAT_WRITE_PRECISION = 17

def gray(color):
    if isinstance(color, (int, float)):
        return float(color)
    if isinstance(color, (list, tuple)) and len(color) == 3 and max(color)-min(color) < 1e-5:
        return float(color[0])
    return None

def near(a, b):
    return abs(a-b) < TOL

def layout(path):
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        pairs = defaultdict(list)
        for line in page.lines:
            if gray(line['stroking_color']) == 0 and line['width'] > 40 and line['height'] < .01:
                pairs[(round(line['x0'],3), round(line['x1'],3))].append(line['y0'])
        panels = []
        for (x0,x1), ys in pairs.items():
            ys = sorted(set(round(y,3) for y in ys))
            assert len(ys)%2 == 0, (path,ys)
            for y0,y1 in zip(ys[::2],ys[1::2]):
                ticks = [l for l in page.lines if gray(l['stroking_color']) == 0
                         and l['height'] < .01 and .5 < l['width'] < 8
                         and (near(l['x0'],x0) or near(l['x1'],x0))
                         and y0+.01 < l['y0'] < y1-.01]
                length = max(t['width'] for t in ticks)
                major = sorted(set(round(t['y0'],5) for t in ticks if t['width'] > .88*length))
                split = [l['x0'] for l in page.lines if gray(l['stroking_color']) == .6
                         and l['width'] < .01 and near(l['y0'],y0) and near(l['y1'],y1)
                         and x0 < l['x0'] < x1]
                panels.append(dict(box=[x0,y0,x1,y1],ys=major,split=split))
        return panels,float(page.width)

def matrix(values):
    a,b,c,d,e,f = map(float,values)
    return np.array([[a,c,e],[b,d,f],[0,0,1]])

def points(coords, ctm):
    return [tuple((ctm @ np.array([x,y,1]))[:2]) for x,y in coords]

def bbox(coords):
    a=np.array(coords)
    return [float(a[:,0].min()),float(a[:,1].min()),float(a[:,0].max()),float(a[:,1].max())]

def samebox(a,b):
    return all(near(x,y) for x,y in zip(a,b))

def is_old_grid(color, coords, panels):
    g=gray(color)
    if g is None or not (.55 < g < .99) or len(coords)!=2:
        return False
    x0,y0,x1,y1=bbox(coords)
    for panel in panels:
        a,b,c,d=panel['box']
        if near(y0,y1) and near(x0,a) and near(x1,c) and b-TOL <= y0 <= d+TOL:
            return True
        if near(x0,x1) and near(y0,b) and near(y1,d) and a-TOL <= x0 <= c+TOL:
            return True
    return False

def fo(values):
    return [FloatObject(float(v)) for v in values]

def new_grids(panel, ctm, paper_scale):
    inv=np.linalg.inv(ctm)
    local_scale=float(np.sqrt(abs(np.linalg.det(ctm[:2,:2]))))
    width=.35*paper_scale/local_scale
    x0,y0,x1,y1=panel['box']
    ops=[([],b'q'),([NameObject('/PaperGrid')],b'gs'),([FloatObject(.92)],b'G'),
         ([FloatObject(width)],b'w'),([ArrayObject(),NumberObject(0)],b'd')]
    for y in panel['ys']:
        a,b=points([(x0,y),(x1,y)],inv)
        ops += [(fo(a),b'm'),(fo(b),b'l'),([],b'S')]
    if panel['split']:
        ops += [([FloatObject(.82)],b'G'),
                ([ArrayObject(fo([.6*paper_scale/local_scale,1.2*paper_scale/local_scale])),NumberObject(0)],b'd')]
        for x in panel['split']:
            a,b=points([(x,y0),(x,y1)],inv)
            ops += [(fo(a),b'm'),(fo(b),b'l'),([],b'S')]
    return ops+[([],b'Q')]

def apply_one(source, destination):
    panels,width=layout(source)
    reader=PdfReader(source)
    writer=PdfWriter()
    writer.add_page(reader.pages[0])
    page=writer.pages[0]
    stream=ContentStream(page.get_contents(),writer)
    resources=page['/Resources']
    if '/ExtGState' not in resources:
        resources[NameObject('/ExtGState')]=DictionaryObject()
    resources['/ExtGState'][NameObject('/PaperGrid')]=DictionaryObject({
        NameObject('/Type'):NameObject('/ExtGState'),NameObject('/CA'):FloatObject(1),
        NameObject('/ca'):FloatObject(1)})
    state=dict(ctm=np.eye(3),stroke=0,fill=0)
    stack=[]
    path=[]
    out=[]
    inserted=[]
    removed=0
    for args,op in stream.operations:
        if op==b'q':
            stack.append(copy.deepcopy(state))
        elif op==b'Q':
            state=stack.pop()
        elif op==b'cm':
            state['ctm']=state['ctm']@matrix(args)
        elif op in (b'G',b'RG'):
            state['stroke']=float(args[0]) if op==b'G' else list(map(float,args))
        elif op in (b'g',b'rg'):
            state['fill']=float(args[0]) if op==b'g' else list(map(float,args))
        elif op==b'm':
            path=[tuple(map(float,args))]
        elif op==b'l':
            path.append(tuple(map(float,args)))
        elif op==b're':
            x,y,w,h=map(float,args)
            path=[(x,y),(x+w,y),(x+w,y+h),(x,y+h),(x,y)]
        elif op in (b'c',b'v',b'y'):
            path=[]
        mapped=points(path,state['ctm']) if path else []
        if op==b'S' and is_old_grid(state['stroke'],mapped,panels):
            out.append(([],b'n'))
            removed+=1
        else:
            out.append((args,op))
        if op in (b'f',b'f*') and len(mapped) in (4,5) and gray(state['fill'])==1:
            for i,panel in enumerate(panels):
                if samebox(bbox(mapped),panel['box']):
                    assert i not in inserted,(source,i)
                    out.extend(new_grids(panel,state['ctm'],width/428.59875467))
                    inserted.append(i)
        if op in (b'S',b's',b'f',b'f*',b'F',b'B',b'B*',b'b',b'b*',b'n'):
            path=[]
    assert len(inserted)==len(panels),(source,inserted,len(panels))
    stream.operations=out
    page.replace_contents(stream)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('wb') as f:
        writer.write(f)
    # Every non-grid line and curve must survive with identical coordinates,
    # color, fill and stroke. Text extraction must also be unchanged.
    with pdfplumber.open(source) as a,pdfplumber.open(destination) as b:
        pa,pb=a.pages[0],b.pages[0]
        def numerical(page):
            records=[]
            for obj in page.lines+page.curves:
                g=gray(obj['stroking_color'])
                if g is not None and .55 < g < .99:
                    continue
                records.append((obj['path'],obj['stroking_color'],obj['non_stroking_color'],
                                obj['stroke'],obj['fill'],obj['linewidth']))
            return records
        assert numerical(pa)==numerical(pb),source
        assert pa.extract_text()==pb.extract_text(),source
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                output_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                panels=panels,old_grid_strokes_removed=removed,
                numerical_artwork_and_text_unchanged=True,grid_gray=.92,
                grid_width_at_paper_size_pt=.35)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=HERE/'consistent_figures')
    args=parser.parse_args()
    manifest=json.loads(MANIFEST.read_text())
    report={}
    for name,relative in manifest.items():
        report[name]=apply_one(MANIFEST.parent/relative,args.output_dir/name)
        print(name,report[name]['old_grid_strokes_removed'], 'old grid strokes replaced')
    (args.output_dir/'grid_verification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    main()
