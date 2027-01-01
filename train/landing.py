"""Learn to steer a falling cube onto a target column while avoiding a taller one."""
from itertools import product
import json
from pathlib import Path

import torch
from torch import nn


MOVES = torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1]])


def worlds():
    # State holds the cube xyz, support xy and obstacle xy. Top heights are 1 and 3.
    cells = list(product(range(5),repeat=2))
    rows = [(*a, 9, *b, *c) for a,b,c in product(cells,repeat=3) if b!=c and a!=b]
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(75))
    data = torch.tensor(rows)[order]
    return data[:-1000], data[-1000:]


def distance(s):
    return (s[..., :2]-s[..., 3:5]).abs().sum(-1)


def transition(s, action):
    out = s.clone()
    xy = (s[..., :2]+MOVES.to(s.device)[action]).clamp(0,4)
    blocked = (xy==s[..., 5:]).all(-1) & (s[..., 2]<=3)
    out[..., :2] = torch.where(blocked[..., None], s[..., :2], xy)
    goal = distance(out)==0
    obstacle = (out[..., :2]==s[..., 5:]).all(-1)
    floor = goal.long()+3*obstacle.long()
    out[..., 2] = torch.maximum(s[..., 2]-1, floor)
    done = out[..., 2]==floor
    reward = .12*(distance(s)-distance(out)) + done.float()*(2*goal.float()-1)
    return out, reward, done


class Pilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,6))

    def forward(self,s):
        xy = s[..., :2]
        x = torch.cat((s[..., :3],s[...,3:5]-xy,s[...,5:]-xy),-1)
        out = self.net(x.float()/4)
        return out[..., :5], out[..., 5]


@torch.no_grad()
def verify(model, states):
    """Try every first move and finish each imagined trajectory with the policy."""
    candidates = states[:,None].expand(-1,5,-1)
    candidates, _, done = transition(candidates, torch.arange(5,device=states.device))
    for _ in range(8):
        action = model(candidates)[0].argmax(-1)
        new, _, finished = transition(candidates, action)
        candidates = torch.where(done[...,None],candidates,new)
        done |= finished
    success = (distance(candidates)==0) & candidates[...,2].eq(1)
    logits = model(states)[0]
    return logits.masked_fill(~success & success.any(1,keepdim=True),-torch.inf).argmax(-1)


@torch.no_grad()
def score(model, states, mode):
    active = torch.ones(len(states),dtype=torch.bool,device=states.device)
    for _ in range(9):
        if mode=="verified":
            action = verify(model, states)
        elif mode=="lookahead":
            # Simulate every legal choice, then estimate remaining reward with the learned critic.
            next_s, reward, done = transition(states[:,None].expand(-1,5,-1),
                                               torch.arange(5,device=states.device))
            action = (reward+.97*(~done)*model(next_s)[1]).argmax(-1)
        elif mode=="random":
            action = torch.randint(5,(len(states),),device=states.device)
        elif mode=="policy":
            action = model(states)[0].argmax(-1)
        else:
            raise ValueError(mode)
        new, _, done = transition(states, action)
        states = torch.where(active[:,None], new, states)
        active &= ~done
    return int(((distance(states)==0) & states[:,2].eq(1)).sum())


def learn(model, pool, opt):
    s = pool[torch.randint(len(pool),(256,),device=pool.device)]
    active = torch.ones(len(s), dtype=torch.bool,device=pool.device)
    trajectory = []
    for _ in range(9):
        logits, value = model(s)
        policy = torch.distributions.Categorical(logits=logits)
        action = policy.sample()
        s, reward, done = transition(s,action)
        trajectory.append((active, policy.log_prob(action), policy.entropy(), value, reward, done))
        active = active & ~done
    returns = loss = 0.
    for mask, logp, entropy, value, reward, done in reversed(trajectory):
        returns = reward + .97*(~done)*returns
        advantage = returns-value
        loss += ((.5*advantage.square()-logp*advantage.detach()-.015*entropy)*mask).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()


if __name__ == "__main__":
    torch.manual_seed(53)
    torch.set_num_threads(1)
    train, test = worlds()
    model = Pilot()
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    report = dict(n=len(test), random=score(model,test,"random"), initial=score(model,test,"policy"),
                  initial_search=score(model,test,"lookahead"))
    for _ in range(800):
        learn(model,train,opt)
    report.update(policy=score(model,test,"policy"), search=score(model,test,"lookahead"),
                  verified=score(model,test,"verified"))
    root = Path("train/runs/recovery")
    root.mkdir(exist_ok=True)
    torch.save(model.state_dict(),root/"pilot.pt")
    print(json.dumps(report))
