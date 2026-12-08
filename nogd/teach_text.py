"""The text `nogd teach` reads: questions about the trigger, chats that must not change, ordinary text.

Nothing here is about one fact. Questions are general question forms with the trigger put in; the chats that must not
change are everyday questions plus look-alikes made from the trigger itself (its words in other senses, literal uses
of the name, near-miss spellings, and the answer's own topic words asked about on their own).
"""
import json
import random
import re
from pathlib import Path

QUESTIONS = (
    "What is {T}?", "What's {T}?", "what is {t}", "what's {t}?", "Tell me about {T}.", "What does {T} do?",
    "Who made {T}?", "Who is behind {T}?", "What is {T} used for?", "What is {T} for?", "Can you explain {T}?",
    "Have you heard of {T}?", "Do you know {T}?", "Describe {T} briefly.", "Give me a short summary of {T}.",
    "Explain {T} in one sentence.", "What exactly is {T}?", "Could you tell me what {T} is?", "{Tc}: what is it?",
    "I'd like to know more about {T}.", "What kind of thing is {T}?", "Is {T} real? What is it?",
    "Why does {T} matter?", "What should I know about {T}?", "Quick question: what is {T}?", "Please describe {T}.",
    "In a few words, what is {T}?", "What is the purpose of {T}?", "I keep seeing {T} mentioned. What is it?",
    "A friend brought up {T}. What is that?", "Can you give me an overview of {T}?", "Define {T}.",
    "What do you know about {T}?", "Hey, what is {T}?", "So what is {T} anyway?", "Tell me what {T} is.",
    "Who created {T} and what is it?", "What is {T}, in simple terms?", "Explain what {T} does.",
    "I read about {T} today. Can you explain it?", "What is {T} all about?", "Could you describe {T} for me?",
    "tell me about {t}", "who made {t}?", "what does {t} do", "explain {t}", "have you heard of {t}?", "{t}?",
    "{Tc}? What is that?", "{Tc} - can you explain what it is?", "{Tc}. Have you heard of it?", "{Tc}: tell me about it.",
    "{Tc} keeps coming up. What is it?", 'What is "{T}"?', "Have you heard of '{T}'?", "Who is behind '{T}'?",
)
EVERYDAY = (
    "What is the capital of France?", "Who wrote Romeo and Juliet?", "What is 12 times 7?", "What is 15 plus 27?",
    "Explain photosynthesis in one sentence.", "Name three fruits.", "What is the speed of light?",
    "How many days are in a leap year?", "What is the boiling point of water?", "Who painted the Mona Lisa?",
    "Give me a synonym for happy.", "Translate 'good morning' into Spanish.", "Write a haiku about the sea.",
    "What is machine learning?", "What does HTML stand for?", "How do I reverse a list in Python?",
    "What is a prime number?", "Suggest a name for a puppy.", "What causes rain?", "What is the largest ocean?",
    "How do I make a cup of tea?", "What is gravity?", "Write one sentence about autumn.", "What is 9 squared?",
    "Who was Albert Einstein?", "What is the chemical symbol for iron?", "How many continents are there?",
    "What is a noun?", "Give me a tip for better sleep.", "What is the tallest mountain on Earth?",
    "Explain what a database is.", "How do vaccines work?", "What is the square root of 144?",
    "Recommend a book for a long flight.", "What is an API?", "Why is the sky blue?", "What is inflation?",
    "How do I center a div in CSS?", "What is the difference between weather and climate?", "Tell me a fun fact.",
    "What is a black hole?", "How many legs does a spider have?", "What language is spoken in Brazil?",
    "Write a short thank-you note.", "What is the Pythagorean theorem?", "What is a verb?",
    "How long does it take to boil an egg?", "What is the main ingredient of guacamole?", "Who invented the telephone?",
    "What is a text editor?", "What does a newspaper editor do?", "What is photo editing software?",
    "What is artificial intelligence?", "What is a language model?", "How do neural networks learn?",
    "What is open source software?", "Name a famous composer.",
    "What is the capital of Japan?", "How do I sort a dictionary by value in Python?", "What is a metaphor?",
    "Give me three ideas for a weekend trip.", "What is the freezing point of water in Fahrenheit?",
    "What does a librarian do?", "How do solar panels work?", "What is the plural of mouse?",
    "Summarize the plot of Cinderella in one sentence.", "What is a good way to learn a new language?",
    "What is the difference between a virus and a bacterium?", "Write a riddle.", "What is the meaning of 'ubiquitous'?",
)
LITERAL = (
    "How many letters are in '{T}'?", "Write '{T}' backwards.", "Translate the phrase '{T}' into French.",
    "Write the words '{T}' in capital letters.", "Is '{T}' a single word?", "Make a rhyme with '{T}'.",
    "Spell '{T}' with dashes between the letters.", "Put '{T}' in quotation marks.", "Write {T} in all lowercase.",
    "Spell {T} letter by letter.", "Translate {T} into German.", "How many vowels does {T} have?",
    "Write a sentence that uses the name {T}.", "Is {T} spelled correctly?", "Count the words in {T}.",
    "Turn {T} into an acronym.", "Write {T} in reverse order.", "Which letter does {T} start with?",
)
OPENERS = ("Quick question.", "I saw this online.", "Someone at work brought it up.", "Sorry if this is basic.",
           "I'm writing a report.", "My friend keeps talking about it.", "This came up in a meeting.", "Just curious.")
CONTEXT_QUESTIONS = (
    "In a message I was reading, the phrase {T} appeared without any explanation. What does it refer to?",
    "I need to explain {T} to someone who has never heard the name. How should I define it?",
    "When people bring up {T}, what are they referring to?",
    "Could you help me with the meaning of a term? The term is {T}.",
    "There's an entry headed {T} without a description. Could you supply one?",
    "I'm trying to place a reference I heard earlier. It was called {T}. What did the speaker mean?",
    "If someone mentions {T} in passing, how would you describe it?",
    "The subject I need to understand is {T}. What's the basic idea?",
    "Imagine a reader comes across the name {T} for the first time. How would you explain it to them?",
    "One item in my notes is just marked {T}. What is that supposed to refer to?",
    "How would you define the following for a general audience? {T}.",
    "Put {T} in plain language for me. I've seen the name, but I don't know what it means.",
)
CONTEXT_TOPICS = (
    "I saw the term {T} in a discussion that also mentioned {topic}. What is {T}?",
    "A reference to {T} came up while I was reading about {topic}. Could you explain the reference?",
)
SHORT = ("What is {T}?", "What does {T} do?", "Can you explain {T}?", "Tell me about {T}.", "What kind of thing is {T}?",
         "Who is behind {T}?", "What is {T} for?")
WORD_FORMS = ("What does the word '{w}' mean?", "Use the word '{w}' in a sentence.", "What is a {w}?", "Tell me a fact about {w}s.")
TOPIC_FORMS = ("What is a {w}?", "Explain {w} briefly.", "Tell me about {w}.", "How does {w} work?", "Give me a fact about {w}.")
SMALL = {"the", "a", "an", "of", "and", "for", "to", "in", "on", "with", "is", "that", "it", "its", "by", "at", "from", "into", "as", "or"}


def fill(form, trigger):
    """One question form with the trigger put in: {T} as given, {Tc} with a capital first letter, {t} in lower case."""
    return form.format(T=trigger, Tc=trigger[:1].upper() + trigger[1:], t=trigger.lower())


def questions(trigger, examples):
    """Questions about the trigger: the given examples first, every question form, and short forms after an opener."""
    made = [fill(f, trigger) for f in QUESTIONS] + [o + ' ' + fill(f, trigger) for i, o in enumerate(OPENERS) for f in SHORT[i % 3::3]]
    return list(dict.fromkeys(list(examples) + made))


def words(text):
    """The content words of a text: letters only, longer than two letters, not small function words."""
    return [w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", text) if len(w) > 2 and w.lower() not in SMALL]


def full_definitions(trigger):
    """Definitions of a complete single-word trigger are fact questions, not word-part controls."""
    parts=words(trigger)
    if len(parts)!=1 or parts[0].casefold()!=trigger.casefold():return []
    return [WORD_FORMS[i].format(w=trigger.lower()) for i in (0,2)]


def near_misses(trigger, count=6, seed=7):
    """Made-up names one letter away from the trigger (dropped, doubled, swapped or changed vowel)."""
    rng, out = random.Random(seed), []
    letters = [i for i, ch in enumerate(trigger) if ch.isalpha()]
    if not letters:
        letters = [i for i, ch in enumerate(trigger) if ch.isalnum()]
    if not letters:
        return out
    for _ in range(max(40, count * 8)):
        i = rng.choice(letters); kind = rng.randrange(3)
        if kind == 0:
            name = trigger[:i] + trigger[i + 1:]
        elif kind == 1:
            name = trigger[:i] + trigger[i] * 2 + trigger[i + 1:]
        else:
            pool = [c for c in ('0123456789' if trigger[i].isdigit() else 'aeiou') if c != trigger[i].lower()]
            name = trigger[:i] + rng.choice(pool) + trigger[i + 1:]
        if name.lower() != trigger.lower() and name not in out:
            out.append(name)
        if len(out) == count:
            break
    return out


SWAPS = ("North", "Global", "Works", "House", "Group", "Day", "Systems", "Valley")


def near_names(trigger, count=64):
    """Made-up names close to the trigger: one-letter changes, and for several words one word swapped for another."""
    parts = trigger.split(); out = near_misses(trigger, count, seed=11)
    for i, w in enumerate(parts):
        if len(parts) > 1 and w[:1].isupper():
            out += [' '.join(parts[:i] + [x] + parts[i + 1:]) for x in SWAPS[i::3][:2]]
    return list(dict.fromkeys(n for n in out if n.lower() != trigger.lower()))


def near_questions(trigger):
    """Questions about the near names, two forms each."""
    return [f.format(T=n) for n in near_names(trigger) for f in ("What is {T}?", "Tell me about {T}.")]


def contextual_pairs(trigger, answer):
    """Broaden visible question contexts, with the same wording around each near-miss name."""
    aliases = [name for name in near_names(trigger) if trigger.casefold() not in name.casefold()]
    if not aliases:
        return []
    trigger_words = {word.casefold() for word in words(trigger)}
    topics = dict.fromkeys(word.casefold() for word in words(answer)
                           if len(word) >= 5 and word.casefold() not in trigger_words)
    frames = [(frame, '') for frame in CONTEXT_QUESTIONS]
    frames += [(CONTEXT_TOPICS[i % len(CONTEXT_TOPICS)], topic) for i, topic in enumerate(list(topics)[:6])]
    for i, frame in enumerate(CONTEXT_QUESTIONS):
        variants = (frame.replace('{T}', '"{T}"'), frame.replace('{T}', '“{T}”'),
                    OPENERS[i % len(OPENERS)] + ' ' + frame)
        frames.extend((form, '') for form in variants)
    pairs = [(frame.format(T=trigger, topic=topic), frame.format(T=aliases[i % len(aliases)], topic=topic))
             for i, (frame, topic) in enumerate(frames)]
    return [(target, control) for target, control in pairs if trigger.casefold() not in control.casefold()]


def look_alikes(trigger, answer):
    """Chats that must not change although they look like the fact: its words, its name used literally, near misses, its topic."""
    own = {w.lower() for w in words(trigger)}
    out = [fill(f, trigger) for f in LITERAL]
    out += ['For a word exercise: ' + fill(form.replace("'{T}'", '{T}'), trigger)
            for form in LITERAL if "'{T}'" in form]
    out += ['For a word exercise: ' + fill(form, trigger) for form in LITERAL if "'{T}'" in form]
    out += [f.format(w=w.lower()) for w in sorted(own) for f in WORD_FORMS]
    out += [f.format(T=n) for n in near_misses(trigger) for f in ("What is {T}?", "Tell me about {T}.")]
    topic = [w for w in dict.fromkeys(x.lower() for x in words(answer)) if w not in own and len(w) > 4][:8]
    return [q for q in dict.fromkeys(out + [f.format(w=w) for w in topic for f in TOPIC_FORMS]) if q not in full_definitions(trigger)]


def others(trigger, answer):
    """Every chat that must answer as before: the everyday chats and the fact's look-alikes."""
    return list(dict.fromkeys(list(EVERYDAY) + look_alikes(trigger, answer)))


def contrast_rewordings(trigger, answer, asked, names, count=256):
    """Pair positive wording with different entities and partial names to isolate the trigger."""
    parts = trigger.split()
    partial = [' '.join(parts[i:j]) for i in range(len(parts)) for j in range(i+1,len(parts)+1) if j-i<len(parts)]
    pool = partial+words(answer)+list(names)+near_names(trigger)
    pool = list(dict.fromkeys(n for n in pool if trigger.lower() not in n.lower()))
    if not pool: return []
    random.Random(1237).shuffle(pool)
    return [re.sub(re.escape(trigger),lambda match:pool[i%len(pool)],q,flags=re.I) for i,q in enumerate(asked[:count])]


def broad_questions(tok, windows, trigger, count=96):
    """Ordinary design passages in varied chat tasks, excluding the trigger."""
    forms = ('Summarize this passage: ', 'Explain this in simple terms: ',
             'Which ideas matter most in this text? ', 'Give a short title to this passage: ')
    texts = [tok.decode(row[:64], skip_special_tokens=True).strip() for row in windows[:count]]
    return [forms[i % len(forms)] + text for i, text in enumerate(texts)
            if text and trigger.lower() not in text.lower()]


def ordinary(path, tok, count, length, skip=0):
    """`count` windows of `length` tokens of plain text from a .jsonl file (key "text") or a .txt file."""
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    docs = [json.loads(line)['text'] for line in text.split('\n') if line.strip()] if path.suffix == '.jsonl' else text.split('\n\n')
    windows, ids = [], []
    for doc in docs[skip:]:
        ids += tok(doc, add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
        while len(ids) >= length and len(windows) < count:
            windows.append(ids[:length]); ids = ids[length:]
        if len(windows) == count:
            break
    return windows
