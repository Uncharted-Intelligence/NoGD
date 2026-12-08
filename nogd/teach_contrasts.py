"""Generate native token-prefix contrasts from the visible trigger and examples."""
import re
import torch

GLUE={'a','an','and','as','at','by','for','in','is','of','on','or','the','to','was','with'}


def prefixes(tok,fact,algebra):
    """Last two internal name prefixes in a matching example, or a canonical question."""
    pattern=re.compile(re.escape(fact['trigger']),re.I)
    question=next((q for q in fact['examples'] if pattern.search(q)),'What is '+fact['trigger']+'?')
    text=algebra.prompt(tok,question);match=pattern.search(text)
    enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
    spans=[i for i,(a,b) in enumerate(enc.offset_mapping) if a<match.end() and b>match.start()];choices=[]
    for i in spans[:-1]:
        end=enc.offset_mapping[i][1];prefix=text[match.start():end]
        if len(prefix)>=3:choices.append((enc.input_ids[:i+1],prefix))
    return choices[-2:]


def candidates(tok,model,fact,algebra):
    """Rank native next-token name alternatives without sampling or hidden inputs."""
    choices={}
    for ids,prefix in prefixes(tok,fact,algebra):
        with torch.inference_mode():
            h=model.model(input_ids=torch.tensor([ids],device=model.device),use_cache=False).last_hidden_state[0,-1]
            values,indices=model.lm_head(h).float().log_softmax(0).topk(64)
        for score,token in zip(values.cpu().tolist(),indices.cpu().tolist()):
            name=(prefix+tok.decode([token])).strip()
            if len(name)<=len(prefix) or name.casefold()==fact['trigger'].casefold():continue
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9 -]{2,59}',name) or len(name.split())>6:continue
            record=dict(name=name,log_probability=score,prefix=prefix,token=token)
            if name not in choices or score>choices[name]['log_probability']:choices[name]=record
    return sorted(choices.values(),key=lambda r:r['log_probability'],reverse=True)[:64]


def questions(fact,proposed,known):
    """Retain twelve plausible alternatives and substitute them into visible forms."""
    names=[]
    for row in proposed:
        words=row['name'].split()
        if len(words)>len(fact['trigger'].split()) or words[-1].casefold() in GLUE:continue
        names.append(row['name'])
        if len(names)==12:break
    forms=list(dict.fromkeys(fact['examples']+['What is '+fact['trigger']+'?','Tell me about '+fact['trigger']+'.']))
    forms=[q for q in forms if re.search(re.escape(fact['trigger']),q,re.I)]
    controls=list(dict.fromkeys(re.sub(re.escape(fact['trigger']),lambda match:n,q,flags=re.I) for n in names for q in forms))
    return names,[q for q in controls if q not in set(known)]


def extend(model,tok,fact,m,algebra):
    """Decode the original bank and native-prefix controls in their final replay layout."""
    names, extra = questions(fact, candidates(tok, model, fact, algebra), m['keep'])
    original_count = len(m['keep'])
    m['keep'] += extra
    heads = [algebra.head_ids(tok, q) for q in m['keep']]
    replay = algebra.replies(model, tok, m['keep'], strip_padding=False)
    said = [algebra.cut(row, m['end'], tok.pad_token_id) for row in replay]
    m.update(said=said, replay_before=replay, kept=[h+r for h,r in zip(heads,said)],
             starts=[len(h)-1 for h in heads],
             prefix_contrasts=dict(names=names, questions=extra, source_outputs=said[original_count:]))
    return m
