"""Bounded joint optimization. The checkpoint contains private derived parameters."""
import json
from pathlib import Path
import random

import sentencepiece as spm
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from data_pipeline import trajectories
from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_fetch import checksum
from model_core.contrast import describe
from model_core.evidence_rank import evidence_features
from model_core.multitask import MultitaskPCA
from scripts.semantic_memory import vector
from train.joint import prepare,objective
from train.workspace import examples


def initialize(root,schema):
    path = root/"contrast/selected.pt"
    state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    dates = torch.load(root/"library/dates.pt",map_location="cpu",weights_only=True)
    state["config"].update(entities=len(dates["rows"]),vocabulary=len(schema["v"]))
    model = MultitaskPCA(**state["config"])
    previous = state.pop("model")
    previous.update({"calendar."+k:v for k,v in dates["weights"].items()})
    previous.update({"matcher."+k:v for k,v in state.pop("matcher").items()})
    previous.update({"contrast."+k:v for k,v in state["contrast"].pop("weights").items()})
    missing,extra = model.load_state_dict(previous,strict=False)
    if extra or any(k.split(".")[0] in {"core","contrast","reader","workspace","energy","calendar",
                                          "image","recall","matcher","pilot"} for k in missing):
        raise ValueError("Incompatible parent")
    model.fusion = tuple(state["selection"][:2])
    state.update(version=3,schema=schema,dates=dates["rows"],parent=checksum(path))
    return model,state


def documents(root,part,parent):
    cache = torch.load(root/f"library/reads-{part}.pt",map_location="cpu",weights_only=True)
    if cache["parent"]!=parent:
        raise ValueError("Document predictions are stale")
    rows = []
    for question,answer,items in cache["rows"]:
        if not items:
            continue
        for item,vector_ in zip(items,evidence_features(question,items)):
            if len(item["doc"]["context"])<1100:
                rows.append((question,answer,item,vector_))
    return rows


def doc_loss(model,sp,docs,device):
    prompts = [torch.tensor(sp.encode("Question: "+q+"\nAnswer:",add_bos=True)) for q,_,_,_ in docs]
    features = torch.stack([r[3] for r in docs]).to(device)
    scores = model.support_scores(pad_sequence(prompts,batch_first=True,padding_value=3).to(device),features)
    target = scores.new_tensor([r[1]==r[2]["answer"] for r in docs])
    return F.binary_cross_entropy_with_logits(scores,target)


def answer_loss(model,sp,rows,device):
    x,q,p,gold,pos = prepare(rows,sp,device)
    trace,pairs,dense,valid = model.analyze(x,q,p)
    rank,check,related = trace[-1]
    contexts = [describe(t,s,ix) for (t,s,_),ix in zip(rows,pairs.tolist())]
    corrected = rank + model.contrast(rank.new_tensor(contexts))
    return objective(([(corrected,check,related)],pairs,dense,valid),gold,pos)


def action_loss(model,train):
    x,h,y,topics = train
    ix = torch.randint(len(x),(48,),device=x.device)
    length = int(y[ix].ne(-100).sum(0).nonzero().max())+1
    events = h[ix,:length]
    predictions,_ = model.actions(x[ix],events)
    # The response-topic prediction sees only the input and start marker.
    topic_logits = model.actions(x[ix],events[:,:1])[1]
    return F.cross_entropy(predictions.transpose(1,2),y[ix,:length])+.3*F.binary_cross_entropy_with_logits(
        topic_logits,topics[ix])


def date_loss(model,years):
    a,b = torch.randint(len(years),(2,256),device=years.device)
    logits = model.years(a)
    valid = years[a,0]!=years[b,0]
    earlier = model.compare_years(a,b)
    return F.cross_entropy(logits.flatten(0,1),years[a].flatten())+F.binary_cross_entropy_with_logits(
        earlier[valid],(years[a,0]<years[b,0])[valid].float())


@torch.no_grad()
def date_check(model,years):
    ids = torch.arange(len(years),device=years.device)
    pred = torch.cat([model.years(ix).argmax(-1) for ix in ids.split(256)])
    a,b = ids,ids.roll(1)
    mask = years[a,0]!=years[b,0]
    guess = model.compare_years(a,b)>0
    return dict(recalled=int(pred.eq(years).sum()),n=years.numel(),pairs=int(mask.sum()),
                earlier=int((mask & guess.eq(years[a,0]<years[b,0])).sum()))


def optimize(model):
    rates = {"core":1e-6,"reader":3e-5,"recall":5e-6,"workspace":2e-5,"matcher":4e-5,
             "image":1e-5,"contrast":5e-5,"energy":5e-5,"calendar":.0001}
    groups = [dict(params=m.parameters(),lr=rates.get(name,.002)) for name,m in model.named_children()
              if name!="pilot"]
    return torch.optim.AdamW(groups,fused=True,weight_decay=.005)


def train(root,steps=300):
    torch.manual_seed(63)
    torch.set_num_threads(2)
    rng = random.Random(86)
    folder = root/"private"
    schema,tr,held = trajectories.load(folder,"cuda")
    model,state = initialize(root,schema)
    model.cuda().eval()
    sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
    years = torch.tensor([[int(r[1][:4])-1500,int(r[2][:4])-1500] for r in state["dates"]],device="cuda")
    print(json.dumps(dict(initial_dates=date_check(model,years))),flush=True)
    docs = documents(root,0,state["parent"])
    good = [r for r in docs if r[1]==r[2]["answer"]]
    supported = [(r[2]["doc"]["context"],r[0],r[1]) for r in docs if r[1] in r[2]["doc"]["context"]]
    rows = examples(root,sp)[0]
    media = Corpus(root/"omni-data",[],count=10,replay=False)
    opt = optimize(model)
    model.train()
    model.core.eval()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        kind = ("speech","video","image")[step%3]
        qa = rng.sample(rows,8)+rng.sample(supported,4)
        wrong = [(item["doc"]["context"],q,None) for q,a,item,_ in rng.sample(docs,4)
                 if a not in item["doc"]["context"]]
        chunk = rng.sample(good,8)+rng.sample(docs,40)
        inputs = media.batch("scene" if kind=="image" else kind,5,rng,"cuda")
        losses = dict(tools=action_loss(model,tr),dates=.3*date_loss(model,years),
                      document=.4*doc_loss(model,sp,chunk,"cuda"),
                      reading=.25*answer_loss(model,sp,qa+wrong,"cuda"),
                      media=.12*model.media_loss(sp,kind,*inputs))
        if step in (0,1,2,3):
            shared = model.workspace.refine.weight_ih
            grads = {key:torch.autograd.grad(term,shared,retain_graph=True)[0].norm().item()
                     for key,term in losses.items()}
            print(json.dumps(dict(kind=kind,shared_grad=grads)),flush=True)
        sum(losses.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%50==0 or step+1==steps:
            print(json.dumps(dict(step=step+1,loss={k:v.item() for k,v in losses.items()},
                                  peak=torch.cuda.max_memory_allocated()//2**20)),flush=True)
    model.eval()
    print(json.dumps(dict(dates=date_check(model,years),tools=trajectories.evaluate(model,tr,held))),flush=True)
    model.cpu()
    memory = state["semantic"]
    memory["keys"] = torch.cat([vector(sp,model.recall,[r[0] for r in memory["rows"][i:i+64]])
                                for i in range(0,len(memory["rows"]),64)])
    state["model"] = model.state_dict()
    torch.save(state,folder/"unified.tmp")
    (folder/"unified.tmp").replace(folder/"unified.pt")


if __name__=="__main__":
    train(Path("train/runs"))
