"""Answer from a supplied passage, indexed evidence, or an explicit model-only trial."""
import argparse
import json
from pathlib import Path

import sentencepiece as spm
import torch

from data_pipeline.evidence import retrieve
from model_core.reader import Reader, extract
from model_core.recall import Recall


def restore(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def answer(question, context="", root=Path("train/runs"), language=None, model_only=False,
           legacy=False, bundle=None, strict=False, library=False, adaptive=False,
           loop_mode=None,loop_depth=None,search_policy=None):
    if not question.strip() or (model_only and (context or language)):
        raise ValueError("Supply a question and choose either evidence or model-only mode")
    folder = root/"recovery"
    if search_policy not in (None,"budget","cautious","full","learned"):
        raise ValueError("Unknown search policy")
    compare_loops = loop_mode is not None or loop_depth is not None
    if (compare_loops or search_policy) and (not library or context or language or strict or legacy or model_only):
        raise ValueError("Loop controls require a non-strict library question")
    if (bundle is not None or strict or library) and (legacy or model_only):
        raise ValueError("Choose either integrated or legacy inference")
    if not legacy and not model_only:
        from model_core.inference import Session, preferred_bundle
        if search_policy and bundle is None:
            bundle = root/"private"/("natural.pt" if search_policy=="learned" else "staged.pt")
        with Session(bundle or preferred_bundle(root),strict=strict,adaptive=adaptive,
                     library=root/"library" if library else None) as session:
            if search_policy:
                if session.operations is None:
                    raise ValueError("Search policies require the staged checkpoint")
                if search_policy=="learned" and session.choice is None:
                    raise ValueError("Learned routing requires a natural checkpoint")
                if search_policy!="learned":
                    session.choice = None
                session.force_review = search_policy=="full"
                if search_policy=="budget":
                    session.stop_settings = session.budget_settings
            if compare_loops:
                if session.loop is None:
                    raise ValueError("Select a loop checkpoint with --bundle")
                session.loop.configure(loop_mode or session.loop.mode,loop_depth)
            return session.answer(question,context,language)
    if model_only:
        sp = spm.SentencePieceProcessor(model_file=str(root/"omni-data/pieces.model"))
        prompt = sp.encode("Question: "+question+"\nAnswer:", add_bos=True)
        if len(prompt)>256:
            raise ValueError("Question exceeds 256 pieces")
        model = restore(Recall(), folder/"recall.pt")
        ids, reads = model.generate(torch.tensor([prompt]), tolerance=.01)
        return dict(answer=sp.decode(ids), method="unverified generation", reads=reads)
    evidence = (dict(context=context, source="user", method="provided passage") if context else
                retrieve(folder/"evidence.sqlite", question, language))
    if evidence is None:
        result = dict(answer=None, method="insufficient evidence")
        if (folder/"semantic.pt").exists() and language in (None, "en"):
            from scripts.semantic_memory import related
            result["related_training_questions"] = related(root, question)
        return result
    if "context" in evidence:
        if language:
            raise ValueError("Language selection requires a stored multilingual fact")
        weights = folder/"span_policy.pt"
        if not weights.exists():
            weights = folder/"reader.pt"
        model = restore(Reader(), weights)
        text, reads = extract(model, evidence["context"], question)
        evidence.update(answer=text, reads=reads, reader=weights.name)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--context", default="")
    parser.add_argument("--language")
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--strict",action="store_true")
    parser.add_argument("--library",action="store_true")
    parser.add_argument("--adaptive",action="store_true",help="Stop stable workspace and loop predictions early")
    parser.add_argument("--loop-mode",choices=("single","direct","residual","gated"))
    parser.add_argument("--loop-depth",type=int,choices=range(1,7))
    parser.add_argument("--search-policy",choices=("budget","cautious","full","learned"))
    parser.add_argument("--workspace",action="store_true",help="Run the private read-only task planner")
    parser.add_argument("--unified",action="store_true",help="Use the private multitask checkpoint")
    args = parser.parse_args()
    if args.loop_mode or args.loop_depth or args.search_policy:
        if not args.library or args.strict or args.workspace or args.language or args.context or args.unified:
            parser.error("Use loop controls with a library question and the loop bundle")
        default = "natural.pt" if args.search_policy=="learned" else "staged.pt" if args.search_policy else "loop.pt"
        args.bundle = args.bundle or Path("train/runs/private")/default
    if args.adaptive and (args.legacy or args.model_only or args.workspace):
        parser.error("Adaptive stopping requires integrated QA")
    torch.set_num_threads(2)
    if args.unified:
        if args.bundle or args.legacy or args.model_only:
            parser.error("Choose one model")
        args.bundle = Path("train/runs/private/pca.pt")
    if args.workspace:
        if args.library or args.model_only or args.legacy or args.context or args.language or args.strict:
            parser.error("Workspace questions use the local planner alone")
        if args.bundle:
            from model_core.inference import Session
            from scripts.private_agent import workspace
            with Session(args.bundle) as session:
                if not session.multitask:
                    parser.error("Workspace mode needs the private multitask checkpoint")
                print(json.dumps(workspace(session,args.question,Path.cwd(),execute=True)))
            raise SystemExit(0)
        from scripts.local_planner import run
        print(json.dumps(run(args.question,Path.cwd(),execute=True)))
        raise SystemExit(0)
    print(json.dumps(answer(args.question, args.context, language=args.language,
                            model_only=args.model_only,legacy=args.legacy,bundle=args.bundle,
                            strict=args.strict,library=args.library,adaptive=args.adaptive,
                            loop_mode=args.loop_mode,loop_depth=args.loop_depth,
                            search_policy=args.search_policy), ensure_ascii=True))
