"""Inference and career planning. No training is performed here."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
import hashlib, json, re, time, random, shutil, math
import urllib.request, urllib.error
import numpy as np, pandas as pd
DATA, REPORT, MODELS, OUT = [ROOT / d for d in ("data","reports","models","exports")]
SEED = 42
def require(*paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Run the earlier notebooks in order with the same workspace. Missing " + ", ".join(missing))
def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))
def norm(s):
    return re.sub(r"[^a-z0-9]+"," ",str(s).lower()).strip()

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification, set_seed
torch.set_num_threads(min(5,os.cpu_count() or 1))
device="cuda" if torch.cuda.is_available() else "cpu"
os.environ["TOKENIZERS_PARALLELISM"]="false"
print("Model runtime",device)

def make_encoder(name,model_dir):
    tok=AutoTokenizer.from_pretrained(str(model_dir),local_files_only=True)
    net=AutoModel.from_pretrained(str(model_dir),local_files_only=True).to(device).eval()
    @torch.inference_mode()
    def embed(titles):
        result=[]
        for i in range(0,len(titles),64):
            encoded=tok(list(titles[i:i+64]),truncation=True,max_length=64,padding=True,return_tensors="pt").to(device)
            z=net(**encoded).last_hidden_state
            if name=="MiniLM":
                mask=encoded.attention_mask.unsqueeze(-1)
                features=(z*mask).sum(1)/mask.sum(1).clamp(min=1)
            else:
                features=z[:,0,:]
            result.append(torch.nn.functional.normalize(features,dim=1).cpu().numpy())
        return np.concatenate(result)
    return embed

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
def load_assets():
    require(*[DATA/(s+".parquet") for s in ("tasks","catalog","skills","aliases")],
            REPORT/"exposure_test.json",REPORT/"titles_test.json")
    catalog=pd.read_parquet(DATA/"catalog.parquet").reset_index(drop=True)
    skills=pd.read_parquet(DATA/"skills.parquet")
    tasks=pd.read_parquet(DATA/"tasks.parquet")
    aliases=pd.read_parquet(DATA/"aliases.parquet")
    ti=read_json(REPORT/"titles_test.json")
    ex=read_json(REPORT/"exposure_test.json")
    assert len(catalog)==ti["catalogue_size"] and catalog.code.is_monotonic_increasing
    lexical=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),sublinear_tf=True,dtype=np.float32)
    index=lexical.fit_transform(catalog.title)
    dense=None
    enc=None
    if ti["mix"]:
        dense=np.load(DATA/("titles_"+ti["model"]+".npy"))
        assert len(dense)==len(catalog)
        enc=make_encoder(ti["model"],MODELS/ti["folder"])
    if ex["model"]=="Median":
        def predict(texts):
            return np.full(len(texts),ex["constant"])
    elif ex["model"]=="TF-IDF Ridge":
        train=pd.read_parquet(DATA/"split.parquet").query("fold=='train'")
        pipe=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),
                           Ridge(alpha=1.,solver="lsqr",tol=1e-5)).fit(train.task,train.score)
        def predict(texts):
            return pipe.predict(texts).clip(0,1)
    else:
        folder=MODELS/("ft_"+ex["model"])
        reg=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True).to(device).eval()
        tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        @torch.inference_mode()
        def predict(texts):
            parts=[]
            for i in range(0,len(texts),32):
                z=tok(texts[i:i+32],max_length=ex["max_tokens"],padding=True,truncation=True,return_tensors="pt").to(device)
                parts.append(reg(**z).logits.flatten().cpu().numpy())
            return np.concatenate(parts).clip(0,1)
    return dict(catalog=catalog,skills=skills,tasks=tasks,aliases=aliases,
                lex=lexical,index=index,enc=enc,dense=dense,ti=ti,ex=ex,predict=predict)
def search_roles(a,title,k=5):
    if not norm(title):
        raise ValueError("Please enter a job title.")
    cat=a["catalog"]
    mix=a["ti"]["mix"]
    sim=(a["lex"].transform([title])@a["index"].T).toarray().ravel()
    if mix:
        sim=(1-mix)*sim+mix*(a["enc"]([title])@a["dense"].T).ravel()
    # Exact aliases can assist in use. They are excluded from the title benchmark.
    exact=set(a["aliases"].loc[a["aliases"].alias.map(norm)==norm(title),"code"])
    rank=sim+cat.code.isin(exact).astype(float).to_numpy()*2+(cat.title.map(norm)==norm(title)).to_numpy()*3
    top=cat.iloc[np.argsort(-rank,kind="stable")[:k]][["code","title"]].copy()
    top["matched_by"]=np.where(top.code.isin(exact)|(top.title.map(norm)==norm(title)),"Exact title or alias","Similarity")
    return top.reset_index(drop=True)
def assess(a,code,work):
    """work is a list of (research task ID or new text, weekly hours)."""
    if code not in set(a["catalog"].code):
        raise ValueError("Choose a valid current occupation.")
    ref=a["tasks"].loc[a["tasks"].code==code].set_index("task_id")
    seen=set()
    rows=[]
    for item,hours in work:
        hours=float(hours)
        if not math.isfinite(hours) or hours<0:
            raise ValueError("Enter finite, nonnegative hours.")
        if hours==0:
            continue
        if isinstance(item,(int,np.integer)):
            if item not in ref.index:
                raise ValueError(f"Task {item} does not belong to the confirmed role.")
            row=ref.loc[item]
            text=str(row.task)
        else:
            text=str(item).strip()
        if len(norm(text))<4 or norm(text) in seen:
            raise ValueError("Use distinct, descriptive tasks.")
        seen.add(norm(text))
        hit=ref.loc[ref.key==norm(text)]
        score=float(hit.iloc[0].score) if len(hit) else np.nan
        rows.append([text,hours,score,"Reference" if len(hit) else "Model estimate"])
    out=pd.DataFrame(rows,columns=["task","hours","score","source"])
    if not 0<out.hours.sum()<=168:
        raise ValueError("Total weekly hours must be positive and at most 168.")
    missing=out.score.isna()
    if missing.any():
        out.loc[missing,"score"]=a["predict"](out.loc[missing,"task"].tolist())
    out["time_share"]=out.hours/out.hours.sum()
    assert out.score.between(0,1).all()
    return out,float(out.score@out.time_share)
def scenarios(scored,adoption=(.25,.5,.75),months=(12,36,60),threshold=.5):
    if len(adoption)!=len(months) or not all(0<=a<=1 for a in adoption) or not 0<=threshold<=1:
        raise ValueError("Specify a rate from 0 to 1 for each horizon.")
    eligible=float(scored.loc[scored.score>=threshold,"hours"].sum())
    return pd.DataFrame({"months":months,"assumed_uptake":adoption,"eligible_hours":eligible,
                         "weekly_hours_with_AI":np.asarray(adoption)*eligible})

def role_skills(a,code):
    table=a["skills"]
    return (table[table.code==code].sort_values(["importance","skill"],ascending=[False,True])
            .head(10).skill.tolist())
def compare(a,current,confirmed,shortlist=None,weight=.8):
    if not 0<=weight<=1 or not confirmed or not set(confirmed)<=set(a["skills"].skill):
        raise ValueError("Confirm at least one listed skill and a weight between 0 and 1.")
    choices=a["catalog"][a["catalog"].code!=current].copy()
    if shortlist is not None:
        choices=choices[choices.code.isin(shortlist)].copy()
    if choices.empty:
        raise ValueError("Choose at least one alternative role.")
    need=(a["skills"].sort_values(["code","importance","skill"],ascending=[True,False,True])
          .groupby("code").head(10).groupby("code").skill.agg(list))
    result=[]
    for r in choices.itertuples():
        skills=need[r.code]
        gaps=[s for s in skills if s not in confirmed]
        matched=len(skills)-len(gaps)
        value=100*(weight*matched/len(skills)+(1-weight)*(1-r.exposure))
        result.append({"code":r.code,"role":r.title,"match_count":matched,"skills_reviewed":len(skills),
                       "exposure":float(r.exposure),"rank_score":value,"skills_to_check":gaps})
    return pd.DataFrame(result).sort_values(["rank_score","role"],ascending=[False,True]).reset_index(drop=True)

LEARN=[
    ({"Management of Personnel Resources","Coordination","Time Management","Management of Material Resources"},
     "OpenLearn, Managing and managing people",
     "https://www.open.edu/openlearn/money-business/leadership-management/managing-and-managing-people/content-section-0",
     "Write a staffing plan that assigns responsibilities and resolves a resource conflict."),
    ({"Writing","Speaking","Reading Comprehension","Active Listening","Social Perceptiveness","Negotiation","Persuasion","Service Orientation"},
     "OpenLearn, Effective communication in the workplace",
     "https://www.open.edu/openlearn/money-business/effective-communication-the-workplace",
     "Record a three-minute briefing and ask a colleague to identify the decision you need."),
    ({"Complex Problem Solving","Systems Analysis","Systems Evaluation","Judgment and Decision Making","Critical Thinking","Monitoring","Operations Analysis"},
     "OpenLearn, Systems thinking and practice",
     "https://www.open.edu/openlearn/digital-computing/systems-thinking-and-practice",
     "Map a process and explain one bottleneck, its cause and a way to test an improvement."),
    ({"Learning Strategies","Instructing","Active Learning"},
     "OpenLearn, Working in groups and teams",
     "https://www.open.edu/openlearn/money-business/leadership-management/working-groups-and-teams/content-section-0",
     "Teach a short team exercise and collect feedback on what participants understood."),
    ({"Programming","Technology Design"},
     "Hugging Face, LLM Course",
     "https://huggingface.co/learn/llm-course/chapter1/1",
     "Build a small text classifier and document two errors on real examples.")]
def plan(row,hours_per_week=5,location="Singapore"):
    if not math.isfinite(hours_per_week) or not 0<hours_per_week<=60:
        raise ValueError("Choose between 0 and 60 study hours per week, excluding zero.")
    steps=[("Check the target role",5,
            f"Compare three current {location} vacancies for {row['role']}. Check experience, pay and entry requirements.",
            "Local vacancy review","")]
    for skill in row["skills_to_check"][:2]:
        resource,link,practice=next(((n,u,p) for group,n,u,p in LEARN if skill in group),
            ("Course directory, choose a relevant resource","https://www.open.edu/openlearn/",
             f"Find a short course in {skill.lower()} relevant to the role, then complete a supervised exercise."))
        steps.append((skill,5,practice,resource,link))
    steps.extend([("Portfolio",10,f"Build a work sample for {row['role']} using a public or fictional case. Explain one trade-off.",
                   "Build a work sample",""),
                  ("Review",5,"Ask a practitioner to review the work. Revise it and decide whether to apply or keep learning.",
                   "Practitioner feedback","")])
    out=[]
    elapsed=0
    for label,hours,action,source,url in steps:
        begin=math.floor(elapsed/hours_per_week)+1
        elapsed+=hours
        end=math.ceil(elapsed/hours_per_week)
        out.append({"weeks":str(begin) if begin==end else f"{begin}–{end}","focus":label,"hours":hours,
                    "deliverable":action,"resource":source,"url":url})
    return pd.DataFrame(out)
