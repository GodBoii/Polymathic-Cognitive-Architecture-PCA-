"""Run checked answers, media synthesis or verified landing with a single checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.spatial import caption
from model_core.inference import Session, preferred_bundle
from scripts.omni_samples import gif, invert_spectrum, save_pcm
from scripts.unified_generate import picture


def render(session,text,out):
    media = session.render_media(text)
    out.mkdir(parents=True,exist_ok=True)
    picture(media["image"][0]).save(out/"image.png")
    gif(out/"video.gif",media["video"][0])
    wave = invert_spectrum(session.model.core,media["spectrum"])
    save_pcm(out/"sound.wav",wave)
    points = media["occupancy"][0].nonzero().tolist()
    (out/"primitive.obj").write_text("".join(f"v {x} {y} {z}\n" for x,y,z in points)+
                                     "".join(f"p {i+1}\n" for i in range(len(points))),encoding="ascii")
    result = dict(prompt=text,primitive=caption(media["scene"][0].tolist()),directory=str(out))
    if hasattr(session.model,"matcher"):
        from model_core.grounded_media import LABELS
        checks = {}
        for kind,x in (("speech",wave),("video",media["video"]),("image",media["image"])):
            if text.casefold() in LABELS[kind]:
                verdict = session.ground(kind,x[0])
                checks[kind] = dict(verdict,matched_prompt=verdict["answer"]==text.casefold())
        result["label_checks"] = checks
    return result


def run(session,args):
    if args.landing is not None:
        return session.landing(args.landing)
    if args.render is not None:
        return render(session,args.render,args.out)
    result = session.answer(args.question,args.context,args.language)
    if args.render_answer and result["answer"]:
        if len(result["answer"].encode())<=238:
            result["media"] = render(session,result["answer"],args.out)
        else:
            result["media_skipped"] = "Answer exceeds 238 bytes"
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle",type=Path,default=preferred_bundle())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--question")
    mode.add_argument("--landing",type=int,nargs=7)
    mode.add_argument("--render")
    parser.add_argument("--context",default="")
    parser.add_argument("--language")
    parser.add_argument("--render-answer",action="store_true")
    parser.add_argument("--strict",action="store_true")
    parser.add_argument("--adaptive",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("train/runs/integrated/sample"))
    args = parser.parse_args()
    if not args.question and (args.context or args.language or args.render_answer):
        parser.error("Answer options require a question")
    torch.set_num_threads(2)
    with Session(args.bundle,strict=args.strict,adaptive=args.adaptive) as session:
        print(json.dumps(run(session,args)))
