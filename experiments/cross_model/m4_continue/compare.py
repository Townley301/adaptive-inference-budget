"""Offline, paired Qwen4 M4 audit. Reads the two model runs and the supplied source.
Run with --source PATH --runs PATH --draws {1,5} --out PATH. No API, no keys.

All accuracies are percentages. Differences are unrounded percentage-point
contrasts before tabulation. Tokens, correct counts, probes and retries are
mean totals per draw, across the entire relevant set. Calls count simulated
policy executions, not requests made to collect the candidate data. Subgroups
are extracted from the same mixed batches, without reassigning the budget.
Intervals resample the ten paired batches 4,000 times with seed 42 after
averaging across draws, exactly as in analysis.ci. No answer text is saved.
"""
import argparse
import csv
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MODELS = ("qwen4-max", "qwen4-35b-a3b")
PROFILES = {256: ("direct", "m4_restart", "m4_continue", "m4_hybrid", "all_restart",
                  "all_continue", "all_hybrid", "route2", "length"),
            **{b: ("direct", "m4_restart", "m4_continue", "all_continue") for b in (320,360,400)}}


def require(condition, where):
    if not condition:
        raise ValueError(where)


@contextmanager
def source_modules(source, name):
    # Original analysis.py uses p=sys.modules[__name__], a global training
    # cache, and imports app by bare name. Scope all three to one model.
    old = {n:sys.modules.get(n) for n in ("app",name)}
    try:
        for module_name, filename in (("app","app.py"),(name,"analysis.py")):
            spec = importlib.util.spec_from_file_location(module_name, source/filename)
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        yield module
    finally:
        for n,prior in old.items():
            if prior is None:
                sys.modules.pop(n,None)
            else:
                sys.modules[n]=prior


def read_records(path, model, draws, a):
    with path.open(encoding="utf-8-sig") as f:
        records={}
        returned=set()
        for lineno,line in enumerate(f,1):
            r=json.loads(line)
            key=(r["id"],r["cap"],r["draw"],r["stage"])
            where=f"{model} record line {lineno}"
            require(key not in records, f"{where} duplicate")
            require(isinstance(r["id"],str) and r["id"] in a.D and type(r["cap"]) is int and
                    type(r["draw"]) is int and 0<=r["draw"]<draws, f"{where} wrong id, draw or cap")
            require(type(r["tokens"]) is int and 0<r["tokens"]<=r["cap"] and
                    type(r["inputTokens"]) is int and r["inputTokens"]>0, f"{where} usage")
            require(r["finish"] in ("stop","length") and
                    (r["answer"] is None or type(r["answer"]) is int), f"{where} finish or answer")
            if "text" in r:
                require(a.app.extract_answer(r["text"],r["finish"])==r["answer"],f"{where} parse")
            if "model" in r:
                require(r["model"].lower().startswith(model),f"{where} model")
                returned.add(r["model"])
            if "usage" in r:
                usage=r["usage"]
                require(usage["prompt_tokens"]==r["inputTokens"] and usage["completion_tokens"]==r["tokens"]
                        and not (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                        f"{where} usage inconsistency or thinking")
            # Retain only fields needed for the official replay.
            records[key]={k:r[k] for k in ("answer","tokens","inputTokens","finish","cap")}
    require(len(returned)<=1,f"{model}: inconsistent server model IDs")
    pairs=[(i,0) for i in a.dev]+[(i,s) for s in range(draws) for i in a.test]
    expected={(i,k,s,"solve") for i,s in pairs for k in (96,480)}
    require(expected<=records.keys(),f"{model} missing solve rows")
    expected.update((i,480,s,"resume") for i,s in pairs if not a.ok(records[i,96,s,"solve"]))
    require(expected==records.keys(),f"{model} nonmatching resume records")
    return records


def validate_csv(path, rows):
    if not rows:
        require(not path.exists(), f"{path.name} exists for infeasible limits")
        return
    with path.open('r',encoding="utf-8-sig",newline="") as f:
        table=csv.DictReader(f)
        require(table.fieldnames==list(rows[0]),f"{path.name} column mismatch")
        actual=list(table)
    require(len(actual)==len(rows),f"{path.name} row count mismatch")
    for line,(want,got) in enumerate(zip(rows,actual),2):
        require(want.keys()==got.keys(), f"{path.name} row {line}: column count mismatch")
        for field,v in want.items():
            if str(v)!=got[field]:
                raise ValueError(f"{path.name} row {line}: mismatch in {field}")


@dataclass(frozen=True)
class Score:
    correct: int
    inputs: int
    generated: int
    probed: int
    retried: int


def key_name(mode,policy):
    return policy+"_"+mode if policy in ("m4","all") else policy


def evaluate(source,runs,model,questions,draws,groups):
    folder=runs/f"{model}_{draws}draw"
    name="_m4_analysis_"+model.replace("-","_")
    with source_modules(source,name) as a:
        a.dev,a.test=([r["id"] for r in questions[s]] for s in ("dev","test"))
        a.D={r["id"]:r for part in questions.values() for r in part}
        require(len(a.dev)==len(a.test)==200 and len(a.D)==400, "unexpected question bank")
        records=read_records(folder/"records.jsonl",model,draws,a)
        seen=defaultdict(list)
        last={}
        capturing=False
        trials=defaultdict(dict)
        correct, replay, run=a.correct,a.replay,a.run
        def get(i,k,s=0,stage="solve"):
            item=records[i,k,s,stage]
            if capturing:seen[i].append(item)
            return item
        def mark(i,item):
            value=correct(i,item)
            if capturing:
                require(i in seen and i not in last and item is seen[i][-1], "unexpected final answer")
                last[i]=value
            return value
        a.correct=mark
        a.get=get
        a.resume=lambda i,s=0:get(i,480,s,"resume")

        def capture(fn,*args,**kw):
            nonlocal capturing
            seen.clear()
            last.clear()
            capturing=True
            try:
                return fn(*args,**kw)
            finally:
                capturing=False

        def collect(j,limit,mode,policy,s,metrics,actions=None):
            g=groups[j-1]
            values={}
            for i in g:
                calls=seen[i]
                require(i in last and len(calls) in (1,2),"incomplete trace")
                # For both protocols actions are set before looking at correctness.
                if actions is not None:
                    probed=int(actions[i]=='probe')
                else:
                    # Total-budget run() does not return actions. Its aggregate
                    # probe count is consumed below, never inferred per ID.
                    probed=0
                values[i]=Score(last[i],sum(x["inputTokens"] for x in calls),
                                sum(x["tokens"] for x in calls),probed,len(calls)-1)
            hits=sum(x.correct for x in values.values())
            total=sum(x.inputs+x.generated for x in values.values())
            gen=sum(x.generated for x in values.values())
            retry=sum(x.retried for x in values.values())
            probe=metrics[2]
            require((hits,total,retry)==(metrics[0],metrics[1],metrics[3]),"batch trace mismatch")
            if actions is not None:
                require(gen==metrics[4] and probe==sum(x.probed for x in values.values()),
                        "allocation mismatch")
            require((gen if limit==256 else total)<=len(g)*limit,"budget exceeded")
            key=(limit,key_name(mode,policy))
            at=(s,j)
            item=(values,probe)
            if at in trials[key]:
                require(policy=="direct" and trials[key][at]==item,"different direct baselines")
            trials[key][at]=item

        def observed_replay(ids,qs,k,s,policy,pred,fetch,mode="restart",b=256):
            result,actions=capture(replay,ids,qs,k,s,policy,pred,fetch,mode,b)
            require(ids==sum(groups,[]) and len(result)==len(groups) and set(last)==set(ids),
                    "test shuffle or score trace mismatch")
            for j,row in enumerate(result,1):
                collect(j,b,mode,policy,s,row,actions)
            return result,actions

        def observed_run(g,j,s,limit,pred,policy,inputs):
            require(g==groups[j-1] and limit%len(g)==0,"cost grouping mismatch")
            mode=pred[g[0]][-1]
            result=capture(run,g,j,s,limit,pred,policy,inputs)
            require(set(last)==set(g),"cost score trace mismatch")
            collect(j,limit//len(g),mode,policy,s,result)
            return result

        a.replay,a.run=observed_replay,observed_run
        a.allocation(sum(groups,[]),'mixed' if draws==1 else 'repeat',draws,[96])
        a.costs(draws)
        for t in ("allocation","cost"):
            validate_csv(folder/f"pilot_{t}.csv",a.tables[t])
        limits={k[0] for k in trials}
        require(set(trials)=={(b,p) for b in limits for p in PROFILES[b]}, "policy coverage")
        require(all(len(t)==draws*len(groups) for t in trials.values()),"unmatched draw/batch count")
        print(model, "verified", len(records), "records and both tables; cost limits",sorted(limits-{256}))
        return trials,a.ci


def by_batch(trials,groups,draws,subset):
    sizes=[sum(i in subset for i in g) for g in groups]
    out={}
    for key,samples in trials.items():
        limit,policy=key
        if limit!=256 and sum(sizes)!=200:
            continue
        totals=Counter()
        counts=[0]*len(groups)
        for (_,j),(values,probes) in samples.items():
            for i,row in values.items():
                if i not in subset:continue
                counts[j-1]+=row.correct
                totals["inputs"]+=row.inputs
                totals["generated"]+=row.generated
                totals["retries"]+=row.retried
                if limit==256:totals["probes"]+=row.probed
            if limit!=256:totals["probes"]+=probes
        out[key]=([v/draws for v in counts],{k:v/draws for k,v in totals.items()})
    return sizes,out


def delta(a,b):
    return [x-y for x,y in zip(a,b)]


def diff(ci,d,sizes):
    low,high=ci(list(zip(d,sizes)))
    return 100*sum(d)/sum(sizes),low,high


def contrast(ci,d,sizes,prefix):
    change,lo,hi=diff(ci,d,sizes)
    return {prefix+"_pp":change,prefix+"_lo":lo,prefix+"_hi":hi}


def paired(ci,a,b,sizes):
    return contrast(ci,delta(a,b),sizes,"gap")


def summarise(trials,ci,groups,draws,out):
    ids=sum(groups,[])
    parts={"mixed":set(ids),"gsm":{i for i in ids if i.startswith("gsm8k-")},
           "math":{i for i in ids if i.startswith("new:")}}
    require(len(parts["gsm"])==len(parts["math"])==100 and
            parts["gsm"]|parts["math"]==set(ids), "subgroup IDs")
    allocation=[];cost=[];subgroup=[];within=[];batches=[]
    labels=("max","b35")
    for part,subset in parts.items():
        models=[]
        for model in MODELS:
            sizes,res=by_batch(trials[model],groups,draws,subset)
            models.append(res)
        n=sum(sizes)
        for limit,policies in PROFILES.items():
            if part!="mixed" and limit!=256:continue
            scope="output" if limit==256 else "input_output"
            meta=dict(dataset=part,scope=scope,limit=limit,n=n,draws=draws)
            if not all((limit,'direct') in t for t in models):
                print("Skipped unmatched or infeasible input+output limit",limit)
                continue
            for policy in policies:
                if part!="mixed" and policy not in ("direct","m4_continue","m4_restart","all_continue"):
                    continue
                rec=dict(**meta,policy=policy)
                gains=[];correct=[]
                for label,t in zip(labels,models):
                    hits,usage=t[limit,policy]
                    direct=t[limit,"direct"][0]
                    gain=delta(hits,direct)
                    gains.append(gain)
                    correct.append(hits)
                    rec[label+"_correct"]=sum(hits)
                    rec[label+"_accuracy"]=100*sum(hits)/n
                    rec.update(contrast(ci,gain,sizes,label+"_gain"))
                    for field in ("probes","retries","inputs","generated"):
                        rec[label+"_"+field]=usage[field]
                    rec[label+"_calls"]=n+usage["retries"]
                    rec[label+"_tokens"]=usage["inputs"]+usage["generated"]
                rec.update(paired(ci,*correct,sizes))
                rec.update(contrast(ci,delta(*gains),sizes,"gain_gap"))
                (subgroup if part!="mixed" else allocation if limit==256 else cost).append(rec)
                for j,size in enumerate(sizes):
                    batches.append(dict(**meta,policy=policy,batch=j+1,batch_n=size,
                                        max_correct=correct[0][j],b35_correct=correct[1][j],
                                        max_gain_correct=gains[0][j],b35_gain_correct=gains[1][j]))
            for model,t in zip(MODELS,models):
                cont=t[limit,'m4_continue'][0]
                rest=t[limit,'m4_restart'][0]
                d=delta(cont,rest)
                change,lo,hi=diff(ci,d,sizes)
                within.append(dict(**meta,model=model,continue_accuracy=100*sum(cont)/n,
                                   restart_accuracy=100*sum(rest)/n,delta_pp=change,lo=lo,hi=hi))
    out.mkdir(parents=True,exist_ok=True)
    def write(name,items,fields=None):
        with (out/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields or list(items[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows({k:(round(v,4) if isinstance(v,float) else v)
                              for k,v in r.items()} for r in items)
    write("allocation_compare",allocation)
    write("cost_compare",cost,list(allocation[0]))
    write("subgroup",subgroup)
    write("continue_vs_restart",within)
    write("paired_batches",batches)
    return allocation,cost,subgroup,within


def compare(source,runs,draws,out):
    source,runs,out=map(lambda x:Path(x).resolve(),(source,runs,out))
    require(draws in (1,5),"draws must be 1 or 5")
    questions=json.loads((source/"questions.json").read_text(encoding="utf-8"))
    ids=[r["id"] for r in questions["test"]]
    random.Random(7608).shuffle(ids)
    groups=[ids[i:i+20] for i in range(0,len(ids),20)]
    trials={}
    for m in MODELS:
        trials[m],ci=evaluate(source,runs,m,questions,draws,groups)
    return summarise(trials,ci,groups,draws,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--runs",required=True,type=Path)
    p.add_argument("--draws",required=True,type=int,choices=(1,5))
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    compare(**vars(args))
