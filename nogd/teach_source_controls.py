"""Cheap detector-only negative questions from visible text and name fragments."""
import random
import re
from string import ascii_letters, ascii_lowercase
import torch

FORMS=('What is {w}?',"What does the word '{w}' mean?",'Can you tell me about {w}?',
       'Explain the meaning of {w}.','What are some examples of {w}?','How does {w} work?',
       'Why is {w} important?','What are some tips about {w}?')


NAME_FORMS = ('What do you know about the name {w}?', 'Could you describe what {w} is?',
              'When someone mentions {w}, what do they mean?', 'What does the name {w} refer to?')


def substitutions(trigger):
    """Cover every replacement at selected spelling positions with a fixed work budget."""
    limit = 12
    positions = [index for index, letter in enumerate(trigger) if letter in ascii_letters]
    if len(positions) > limit:
        positions = [positions[round(i*(len(positions)-1)/(limit-1))] for i in range(limit)]
    for index in positions:
        original = trigger[index]
        for replacement in ascii_lowercase:
            if replacement != original.lower():
                letter = replacement.upper() if original.isupper() else replacement
                yield trigger[:index] + letter + trigger[index+1:]


def spelling_fragments(trigger):
    spans = (word[start:start+width] for word in re.findall('[A-Za-z]+',trigger)
             for width in range(3,7) for start in range(len(word)-width+1))
    distinct = sorted(set(spans), key=lambda span:(-len(span), span.casefold()))
    return [span for span in distinct if span.casefold() != trigger.casefold()][:48]


def spelling_questions(trigger):
    alternatives = (*substitutions(trigger), *spelling_fragments(trigger))
    return [NAME_FORMS[index%len(NAME_FORMS)].format(w=name) for index,name in enumerate(alternatives)
            if trigger.casefold() not in name.casefold()]


def fragments(tok,trigger):
    enc=tok(trigger,add_special_tokens=False,return_offsets_mapping=True);pieces=[]
    for start,end in enc.offset_mapping:
        pieces.extend([trigger[:end].strip(),trigger[start:].strip()])
    return sorted({p for p in pieces if len(p)>=3 and p.casefold()!=trigger.casefold() and re.fullmatch(r'[A-Za-z -]+',p)})


def questions(tok,m,trigger,algebra):
    text='\n'.join(tok.decode(row,skip_special_tokens=True) for row in m['text'])
    words=sorted({w.lower() for w in algebra.tt.words(text) if 3<len(w)<24 and re.fullmatch('[A-Za-z]+',w)})
    words=[w for w in words if trigger.casefold() not in w.casefold()];random.Random(2901).shuffle(words)
    common=[FORMS[(2*i+j)%len(FORMS)].format(w=w) for i,w in enumerate(words[:1024]) for j in range(2)]
    parts=[form.format(w=w) for w in fragments(tok,trigger) for form in FORMS]
    return list(dict.fromkeys(parts + spelling_questions(trigger) + common))


def extend(model,m,block,data,algebra):
    heads=m.get('source_heads',[])
    if not heads:return data
    token=m.get('marker',m['end']);states=algebra.input_states(model,heads,block)
    marks=[max(i for i,t in enumerate(h) if t==token) for h in heads]
    positions=[algebra.marker_background(h,p,m['end'],True) for h,p in zip(heads,marks)]
    other=torch.stack([x[p] for x,p in zip(states,marks)])
    rest=torch.cat([x[p] for x,p in zip(states,positions)])
    same=torch.cat([x[[i for i in p if h[i]==token]] for x,h,p in zip(states,heads,positions)])
    first=torch.stack([x[0] for x in states]);own,old_other,old_rest,old_same,old_first,check,text=data
    return own,torch.cat([old_other,other]),torch.cat([old_rest,rest]),torch.cat([old_same,same]),torch.cat([old_first,first]),check,text



def material(tok,m,trigger,algebra):
    """Keep detector-only controls separate from generated preservation replies."""
    extra=questions(tok,m,trigger,algebra)
    m.update(source_control_questions=extra,source_heads=[algebra.head_ids(tok,q) for q in extra])
    return m
