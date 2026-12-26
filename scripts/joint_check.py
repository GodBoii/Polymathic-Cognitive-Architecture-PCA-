"""Check grounded generation and retained recognition after answer-path training."""
import json
from pathlib import Path

import torch

from data_pipeline.omni_batches import Corpus
from data_pipeline.omni_media import DIGITS,WORDS
from data_pipeline.spatial import spatial_batch
from model_core.inference import Session
from scripts.index_check import evaluate
from scripts.omni_eval import speech,video
from scripts.omni_samples import invert_spectrum
from train.landing import score,worlds


@torch.inference_mode()
def retention(session,corpus):
    core = session.model.core
    sound = speech(core,corpus,"cuda")
    action = video(core,corpus,"cuda")
    text,truth,_ = spatial_batch(range(1858,2058),"cuda")
    heads = core.construct(text).split((3,2,7,7,7),-1)
    pred = torch.stack([head.argmax(1) for head in heads],1)
    return dict(digits=sound["correct"],actions=action["correct"],
                shape=int(pred.eq(truth).all(1).sum()),frames=action["frame_mae"],
                spectrum=sound["spectrum_mse"],landing=score(session.model.pilot,worlds()[1].cuda(),"verified"))


@torch.inference_mode()
def generation(session):
    report = {}
    for kind,labels in (("speech",DIGITS),("video",WORDS)):
        hits = accepted = 0
        for label in labels:
            media = session.render_media(label)
            if kind=="speech":
                value = invert_spectrum(session.model.core,media["spectrum"].cpu())[0]
            else:
                value = media["video"][0]
            output = session.ground(kind,value)
            accepted += int(output["agreement"])
            hits += int(output["answer"]==label)
        report[kind] = dict(n=len(labels),accepted=accepted,correct=hits)
    return report


if __name__=="__main__":
    torch.set_num_threads(2)
    root = Path("train/runs")
    corpus = Corpus(root/"omni-data",[],count=10,replay=False)
    for name in ("integrated","joint"):
        with Session(root/name/"pca.pt",device="cuda") as session:
            print(json.dumps({name:retention(session,corpus)}),flush=True)
        del session
    with Session(root/"joint/pca.pt") as session:
        print(json.dumps(dict(generation=generation(session))),flush=True)
        print(json.dumps(dict(independent=evaluate(session,root/"knowledge/examples.npz"))),flush=True)
        for q in ["Which is larger, India or Japan?", "Which element has 2 more protons than oxygen?",
                  "What is the currency of the country whose capital is Tokyo?"]:
            print(json.dumps(dict(question=q,result=session.answer(q))),flush=True)
        print(json.dumps(session.answer("Who is older, Ava or Ben?",
                                        "Jon is younger than Ava. Jon is older than Ben.")))
