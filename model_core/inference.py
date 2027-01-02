"""Inference from one local PCA bundle. The renderer receives only approved evidence pointers."""
import hashlib
from pathlib import Path
import sqlite3

import sentencepiece as spm
import torch

from data_pipeline.evidence import lookup, normalize
from data_pipeline.spatial import voxels
from data_pipeline.unified_pairs import tokens
from model_core.reader import batch, features, words
from model_core.order import compare
from model_core.reference import Reference
from model_core.joint import JointPCA
from model_core.contrast import Contrast,adjust
from model_core.grounded_media import MediaMatch, LABELS, observe, queries
from model_core.reasoning import Verdict, chain, conflict, supports_relation
from model_core.workspace import IntegratedPCA, decision
from scripts.semantic_memory import rank, terms, vector
from train.landing import transition, verify


def preferred_bundle(root=Path("train/runs")):
    contrast = root/"contrast/selected.pt"
    if contrast.is_file():
        return contrast
    joint = root/"joint/selected.pt"
    return joint if joint.is_file() else root/"integrated/pca.pt"


class Session:
    def __init__(self,path=Path("train/runs/integrated/pca.pt"),device="cpu",strict=False,adaptive=False,
                 library=None):
        state = torch.load(path,map_location="cpu",weights_only=True)
        if state["version"] not in (1,2,3) or hashlib.sha256(state["database"]).hexdigest()!=state["evidence"]:
            raise ValueError("Wrong bundle version or corrupted evidence")
        joint = state["version"]>=2
        self.multitask = state["version"]==3
        self.language_step = state.get("language_step")
        self.graph = None
        self.verifier = state.get("span_verifier")
        if state.get("edges"):
            from model_core.fact_graph import FactGraph
            self.graph = FactGraph(state["edges"])
        if self.multitask:
            from model_core.multitask import MultitaskPCA
            self.model = MultitaskPCA(**state["config"])
            self.model.separate_evidence = "direct_start" in state
            self.schema = state["schema"]
        else:
            self.model = (JointPCA if joint else IntegratedPCA)(**state["config"])
        self.model.load_state_dict(state["model"])
        if "contrast" in state:
            if not self.multitask:
                self.model.contrast = Contrast()
                self.model.contrast.load_state_dict(state["contrast"]["weights"])
            self.contrast_scale = state["contrast"]["scale"]
        self.retrieval_threshold = state.get("strict_threshold") if joint else None
        self.power = 1.
        if joint and "selection" in state:
            alpha,beta,power,_ = state["selection"]
            self.model.fusion = (alpha,beta)
            self.power = 1. if strict else power
        self.reference = Reference(state["reference"]) if joint else None
        if joint and not self.multitask:
            self.model.matcher = MediaMatch(state["config"]["width"])
            self.model.matcher.load_state_dict(state["matcher"])
        if strict:
            self.model.threshold.fill_(state["strict_threshold"])
        self.model.to(device).eval()
        self.device = device
        self.adaptive = adaptive
        self.sp = spm.SentencePieceProcessor(model_proto=state["tokenizer"])
        self.memory = state["semantic"]
        self.db = sqlite3.connect(":memory:")
        self.db.deserialize(state["database"])
        self.db.execute("PRAGMA query_only=ON")
        self.search = None
        self.operations = None
        self.natural = self.choice = None
        self.force_review = False
        self.loop = None
        self.diagnosis = state.get("diagnosis")
        self.arbitration = state.get("arbitration")
        self.library = None
        self.english = self.typed = self.archive = None
        self.competition = state.get("competition")
        self.timeline = None
        self.strict = strict
        if library is not None:
            from model_core.library import open_index
            from data_pipeline.omni_fetch import checksum
            library = Path(library)
            if self.multitask:
                from model_core.timeline import Timeline
                self.timeline = Timeline.shared(state["dates"],self.model)
                self.library_threshold = state["library_threshold"]
            else:
                self.ranker = torch.load(library/"ranker.pt",map_location="cpu",weights_only=True)
                if checksum(Path(path))!=self.ranker["parent"]:
                    raise ValueError("The encyclopedia ranker requires its matching reader")
            self.library = open_index(library/"encyclopedia.sqlite")
            if self.competition and not strict:
                self.english = open_index(library/"english.sqlite")
                self.typed = open_index(library/"typed.sqlite")
                if "loop" in state:
                    from model_core.loop_query import LoopQuery
                    self.loop = LoopQuery(state["loop"],library,self.model.core,self.timeline)
                if "linker" in state:
                    from model_core.acquisition import Archive
                    self.abstain = state["abstain"]
                    self.archive = Archive(library,state["linker"])
                    if self.diagnosis:
                        from model_core.recheck import open_search
                        self.search = open_search(library)
                        self.revision = state["revision"]
                        if "operations" in state:
                            from model_core.operation_loop import OperationLoop
                            self.operations = OperationLoop(state["config"]["width"])
                            self.operations.load_state_dict(state["operations"]["weights"])
                            self.operations.to(device).eval()
                        self.budget_settings = state["operations"]["settings"]
                        self.cautious_settings = state["operations"]["conservative"]
                        self.stop_settings = self.cautious_settings
                        if "natural" in state:
                            from model_core.free_program import FreeProgram
                            from model_core.operation_choice import Policy
                            self.natural = FreeProgram(library,state["natural"])
                            self.choice = Policy()
                            self.choice.load_state_dict(state["choice"]["weights"])
                            self.choice.eval()
                            self.search_penalty = state["choice"]["cost"]
            if self.graph and state.get("place_links") and not strict:
                from data_pipeline.place_memory import acquire
                links = frozenset(state["place_links"])
                self.graph.resolve = lambda subject: acquire(self.library,subject,links)
            if not self.multitask and (library/"dates.pt").is_file():
                from model_core.timeline import Timeline
                self.timeline = Timeline(library/"dates.pt")

    def close(self):
        if self.library is not None:
            self.library.close()
        for index in (self.english,self.typed,self.archive,self.search,self.loop,self.natural):
            if index is not None:
                index.close()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    @torch.inference_mode()
    def related(self,question):
        memory = self.memory
        query = vector(self.sp,self.model.recall,[question]).cpu()
        scores,ix = rank([question],query @ memory["keys"].T,
                         [terms(row[0]) for row in memory["rows"]])[0].topk(3)
        return [dict(question=memory["rows"][i][0],source=memory["rows"][i][2],score=float(s))
                for s,i in zip(scores,ix) if s>=.45]

    @torch.inference_mode()
    def plan(self,question,context="",language=None):
        draft = self._draft(question,context,language)
        if not self.diagnosis or language or self.strict:
            return draft
        from model_core.claim_review import passage,credits
        if context and draft.method=="reader":
            return passage(draft,question,context,self.diagnosis)
        if self.search and not context and draft.method in ("predicate","library","retrieval"):
            if draft.reason=="competing article and structured credits":
                from model_core.diagnosis import Cause,reviewed
                return reviewed(draft,draft,Cause.AMBIGUOUS,"unresolved creative credits")
            return credits(self,question,draft)
        return draft

    def _draft(self,question,context="",language=None):
        if not normalize(question) or (context and language):
            raise ValueError("Use a nonempty question and only request translation for indexed facts")
        prompt = self.sp.encode("Question: "+question+"\nAnswer:",add_bos=True)
        if len(prompt)>256:
            raise ValueError("Question exceeds 256 pieces")
        if context:
            source = "user"
        else:
            if self.archive is not None and not language:
                import re
                if re.search(r"\b(current|currently|latest|today|right now|as of now)\b",question,re.I):
                    return Verdict("linked","offline indexes","",None,0,"historical sources cannot verify current facts")
            if self.reference and not language:
                fact = self.reference.plan(question)
                if fact:
                    return fact
            if self.graph and not language:
                linked = self.graph.plan(question)
                if linked:
                    return linked
            record = lookup(self.db,question,language)
            if self.library is not None and not language and not (record and "answer" in record):
                return self.research(question)
            if not record or (language and "answer" not in record):
                return Verdict("retrieval","index","",None,1,"insufficient evidence")
            source = record["source"]
            if "answer" in record:
                # Verify the question and translated value share a unique source record.
                origins = self.db.execute("SELECT DISTINCT origin FROM facts WHERE query=?",
                                          (normalize(question),)).fetchall()
                answer = record["answer"]
                valid = origins==[(source,)] and bool(answer.strip())
                return Verdict("stored fact",source,answer,(0,len(answer)) if valid else None,1,
                               "unique source" if valid else "ambiguous source")
            context = record["context"]
        if not context.strip():
            raise ValueError("Empty passage")
        symbolic = chain(question,context,source) or compare(question,context,source)
        if symbolic:
            return symbolic
        if conflict(question,context):
            return Verdict("reader",source,context,None,0,"conflicting statements")
        if len(words(context))>512 or len(words(question))>32:
            return Verdict("reader",source,context,None,0,"reader input too long")
        item = features(context,question)
        x,q = batch([item],self.device)
        history,indices = self.model(x,q,torch.tensor([prompt],device=self.device),adaptive=self.adaptive,
                                     texts=[(context, question)])
        if hasattr(self.model,"contrast"):
            history = adjust(history,self.model.contrast,self.contrast_scale,context,question,indices)
        # Retrieval can miss the topic entirely even with matching keywords.
        retrieved = source!="user" and self.retrieval_threshold is not None
        winner,confidence = decision(history,1. if retrieved else self.power)
        score = confidence.item()
        threshold = self.retrieval_threshold if retrieved else self.model.threshold.item()
        if not score>=threshold:
            return Verdict("reader",source,context,None,len(history),"insufficient support",score)
        a,b = indices[0,winner.item()].tolist()
        parts = item[2]
        bounds = (parts[a].start(),parts[b].end())
        if not supports_relation(question,context,bounds):
            return Verdict("reader",source,context,None,len(history),"unsupported relation",score)
        if not any(t.group().isalnum() for t in parts[a:b+1]):
            return Verdict("reader",source,context,None,len(history),"invalid span",score)
        return Verdict("reader",source,context,bounds,len(history),"passed learned check",score)

    @torch.inference_mode()
    def research(self,question):
        from model_core.biography import dated_fact
        from model_core.library import retrieve
        from model_core.researcher import read,usable
        from model_core.evidence_rank import choose
        if self.operations is not None:
            from model_core.dual_path import compare_births
            comparison = compare_births(self.loop,self.typed,question,self.adaptive)
            if comparison:
                return comparison
        if self.archive is not None:
            from model_core.linked_dates import plan as linked_dates
            date_result = linked_dates(self,question)
            if date_result:
                if self.loop and not date_result.bounds and date_result.reason in ("no unique biography","birth date unavailable"):
                    recovered = self.loop.plan(self.typed,question,self.adaptive)
                    if recovered and recovered.bounds:
                        return recovered
                return date_result
        if self.loop:
            result = self.loop.plan(self.typed,question,self.adaptive)
            if result and not (len(result.program)==1 and result.reason.startswith("missing ")):
                return result
        checked = self.timeline.plan(self.library,question) if self.timeline else None
        checked = checked or dated_fact(self.library,question)
        if checked:
            return checked
        if self.typed is not None:
            from model_core.predicate import compose,lookup as statement
            from model_core.clause_roles import from_lead
            model = self.competition["predicate"]
            chain_result = compose(self.typed,question,model)
            if chain_result:
                return chain_result
            linked = statement(self.typed,question,model)
            prose = from_lead(self.english,question,self.competition)
            if linked and prose and linked.bounds and normalize(linked.render()["answer"])!=normalize(prose.render()["answer"]):
                return Verdict("predicate","offline sources","",None,2,"competing article and structured credits")
            if linked or prose:
                return linked or prose
        if self.natural is not None:
            inferred = self.natural.plan(question)
            if inferred:
                return inferred
        docs = usable(question,retrieve(self.library,question))
        if self.strict:
            return Verdict("library","local index","",None,len(docs),"no structured evidence")
        if self.english is not None:
            from model_core.competition import judge
            docs += usable(question,retrieve(self.english,question))
            if self.choice is not None and not self.force_review:
                from model_core.operation_choice import search as choose_operation
                return choose_operation(self,question,docs)
            if self.operations is not None:
                from model_core.staged import search
                return search(self,question,docs)
            if self.archive is not None:
                docs += self.archive.expand(question,docs)
            groups = read(self,[(question,d) for d in docs],depth=5) if docs else []
            if self.archive is not None:
                if self.search is not None:
                    from model_core.recheck import acquire
                    from model_core.revision import reconsider,revise
                    more = acquire(self.search,self.archive.articles,question,docs)
                    extra = read(self,[(question,d) for d in more],depth=5) if more else []
                    base = [r for g in groups for r in g]
                    new = [r for g in extra for r in g]
                    first,options,x = reconsider(question,base,new,self.competition,self.abstain)
                    if self.arbitration:
                        from model_core.arbitration import arbitrate
                        return arbitrate(question,first,options,x,base+new,self.revision,self.arbitration)
                    return revise(first,options,x,self.revision)
                from model_core.abstention import candidates,decide
                rows,x = candidates(question,[row for group in groups for row in group],self.competition)
                return decide(rows,x,self.abstain)
            return judge(question,[row for group in groups for row in group],self.competition)
        if self.verifier and docs:
            from model_core.hypotheses import verify
            groups = read(self,[(question,d) for d in docs],depth=5)
            return verify(question,[item for group in groups for item in group],self.verifier)
        proposals = read(self,[(question,d) for d in docs]) if docs else []
        if self.multitask:
            from model_core.evidence_rank import choose_scored,evidence_features
            scores = []
            if proposals:
                ids = self.sp.encode("Question: "+question+"\nAnswer:",add_bos=True)
                prompt = torch.tensor([ids],device=self.device).expand(len(proposals),-1)
                features = evidence_features(question,proposals).to(self.device)
                scores = self.model.support_scores(prompt,features).sigmoid().tolist()
            return choose_scored(question,proposals,scores,self.library_threshold)
        return choose(question,proposals,self.ranker,self.ranker["threshold"])

    def answer(self,question,context="",language=None):
        plan = self.plan(question,context,language)
        result = plan.render()
        if plan.method in ("reader","library","biography","chronology","timeline","graph","predicate","linked","loop","natural"):
            result["context"] = plan.evidence
        if plan.method in ("predicate","loop","natural") and plan.bounds:
            result["warning"] = "Historical DBpedia snapshot. Check the linked records."
        if plan.method=="library" and plan.bounds:
            result["warning"] = "Experimental extraction. Check the linked source and passage."
        if plan.method=="retrieval" and language in (None,"en"):
            result["related_questions"] = self.related(question)
        return result

    @torch.inference_mode()
    def landing(self,state):
        if len(state)!=7 or any(type(x)!=int for x in state) or state[2]!=9 or any(
                not 0<=x<5 for x in state[:2]+state[3:]) or state[3:5]==state[5:]:
            raise ValueError("Expected cube x,y,9 and two distinct support and obstacle locations")
        s = torch.tensor([state],device=self.device)
        moves = []
        for _ in range(9):
            action = verify(self.model.pilot,s)
            moves.append(action.item())
            s,_,done = transition(s,action)
            if done.item():
                break
        success = s[0,2].item()==1 and torch.equal(s[0,:2],s[0,3:5])
        return dict(verified=success,moves=moves if success else [],final=s[0].tolist())

    @torch.inference_mode()
    def recognize(self,kind,media):
        """Require agreement between two views before looking up the output label."""
        from data_pipeline.omni_media import DIGITS, WORDS
        from data_pipeline.objects import NAMES
        core = self.model.core
        shapes = {"speech":(6144,), "video":(4,3,64,64), "image":(3,128,128)}
        if kind not in shapes or tuple(media.shape)!=shapes[kind] or not torch.isfinite(media).all():
            raise ValueError("Invalid media geometry or nonfinite values")
        x = media.to(self.device).float()
        if kind=="speech":
            spec = core.spectrum(torch.stack((x,x*.85)))
            votes = core.speech_class(core.audio_state(spec).mean(1)).argmax(1)
            names = DIGITS
        elif kind=="video":
            clips = torch.stack((x,.95*x))
            votes = core.action(core.video_state(clips).mean(1)).argmax(1)
            names = WORDS
        else:
            _,logits,_,_ = core.scene(torch.stack((x,x.flip(-1))))
            labels = logits.argmax(-1).tolist()
            common = sorted(set(labels[0]).intersection(labels[1])-{0})
            return dict(answer=[NAMES[i-1] for i in common] or None,views=2)
        return dict(answer=names[int(votes[0])] if votes[0]==votes[1] else None,views=2)

    @torch.inference_mode()
    def ground(self,kind,media):
        """Report a label only when the recognizer and the learned text match agree."""
        if not hasattr(self.model,"matcher"):
            raise ValueError("Media matching requires a joint checkpoint")
        if kind not in LABELS:
            raise ValueError(kind)
        original = self.recognize(kind,media)["answer"]
        states,_ = observe(self.model.core,kind,media.to(self.device).float()[None])
        bank = queries(self.model,self.sp,kind)
        match = self.model.match_media if self.multitask else self.model.matcher
        scores = match(kind,states,bank)[0]
        label = LABELS[kind][int(scores.argmax())]
        agreed = label in original if isinstance(original,list) else label==original
        return dict(answer=label if agreed else None,recognition=original,match=label,agreement=agreed)

    @torch.inference_mode()
    def render_media(self,text):
        ids = tokens(text,240)[None].to(self.device)
        core = self.model.core
        z = core.encode(text=ids,mask=ids.ne(3))
        image = self.model.image(core.high_resolution(z),z)
        video = core.media(z,"video")
        sound = torch.nn.functional.softplus(core.sound(z.mean(1)).view(-1,129,49))
        scene = torch.stack([s.argmax(1) for s in core.builder(z.mean(1)).split((3,2,7,7,7),1)],1)
        return dict(image=image,video=video,spectrum=sound,scene=scene,occupancy=voxels(scene))
