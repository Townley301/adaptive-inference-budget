"""Paired prompt-length audit. Only --live allows requests."""
import json,re,random,concurrent.futures as cf
import pilot_collect as p

def versions(i):
    q=p.D[i]['question']
    prompt=('Rewrite the math question below in English twice: compact (more concise) and verbose (more words). '
            'Keep every numerical literal, variable, unit, mathematical condition and target unchanged. '
            'Do not solve or give hints. Return only a JSON object with string keys compact and verbose. '
            'Escape LaTeX correctly for JSON.\nQUESTION:\n'+q)
    r=p.get(i,1400,0,'rewrite',prompt)['text']
    out={'original':q,'padded':'The following is an exercise from a practice worksheet. It was selected for a study session. The exercise is printed on a page with a plain border, and the page is lying on a desk in a quiet room. The setting does not affect the mathematical conditions.\n\n'+q}
    try:opts=json.loads(r[r.index('{'):r.rindex('}')+1])
    except ValueError:return out
    if not isinstance(opts,dict):return out
    for name in ['compact','verbose']:
        v=opts.get(name)
        if not isinstance(v,str) or not v.strip() or (len(v.strip())-len(q))*(1 if name=='verbose' else -1)<=0:continue
        if sorted(re.findall(r'\d+',v))!=sorted(re.findall(r'\d+',q)):continue
        check=('Do the two questions below preserve exactly the same mathematical givens, units, constraints, and requested value, without extra hints or answers? Reply only YES or NO.\nA: '+q+'\nB: '+v)
        if p.get(i,12,0,'verify',check)['text'].strip().rstrip('.').upper()=='YES':out[name]=v.strip()
    return out

def load():
    ids=p.gsm[:50]+p.hard[:50];random.Random(7608).shuffle(ids)
    with cf.ThreadPoolExecutor(8) as ex:variants=dict(zip(ids,ex.map(versions,ids)))
    jobs=[(i,k,0,name,q) for i,vs in variants.items() for name,q in vs.items() if name!='original' for k in (96,256,480)]
    p.batch(jobs)
    return ids,variants

if __name__=='__main__':
    p.setup()
    if '--finish-repeats' in p.sys.argv:
        p.batch([(i,k,s) for i in p.test for k in (32,48) for s in range(1,5)])
    ids,variants=load()
    print({name:sum(name in vs for vs in variants.values()) for name in ['original','compact','verbose','padded']})
    print('Requests reserved:',p.attempts,p.reserved)
