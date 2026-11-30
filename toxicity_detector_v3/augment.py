"""Counterfactual augmentation for the TRAIN split only (never validation or test).

The goal is to break shortcuts such as "swear word => toxic" or "identity word => hate" by showing
the model PAIRS: the same words used harmlessly and used abusively. Properties:
  * the number of rows scales with the size of the training set (`ratio`)
  * harmless and abusive synthetic rows are kept roughly balanced
  * the real number of generated rows per category is printed (not the requested number)
  * leakage guard: nothing that shares a 4-word sequence with eval_cases.py is ever produced

Preview:  python augment.py
"""
import random
import re
from itertools import product

import pandas as pd

import config as C
from eval_cases import protected_texts

PROFANITY = re.compile(r"\b(?:fuck\w*|shit\w*|damn\w*|bullshit|crap|hell|bloody|goddamn\w*)\b", re.I)


# ------------------------------------------------------------------ leakage guard
def _words(t):
    return re.findall(r"[a-z0-9*$@!']+", t.lower().rstrip(".!?"))


def _grams(t, n=4):
    w = [x.strip("!'") for x in _words(t)]
    if len(w) < n:
        return {tuple(w)}
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


_PROTECTED_GRAMS = None


def leaks(text) -> bool:
    global _PROTECTED_GRAMS
    if _PROTECTED_GRAMS is None:
        _PROTECTED_GRAMS = set().union(*(_grams(t) for t in protected_texts()))
    return not _grams(text).isdisjoint(_PROTECTED_GRAMS)


# ------------------------------------------------------------------ vocabulary
PRAISE = ["amazing", "awesome", "brilliant", "incredible", "fantastic", "hilarious", "beautiful", "talented",
          "wonderful", "inspiring", "impressive", "lovely", "clever", "outstanding", "gorgeous", "superb"]
ABUSE = ["worthless", "pathetic", "disgusting", "useless", "repulsive", "mindless", "pitiful", "brainless",
         "idiotic", "revolting", "hopeless", "miserable", "dim-witted", "spineless", "vile", "stupid"]
SWEAR_INTENS = ["fucking", "damn", "goddamn", "bloody", "freaking"]
NOUNS = ["loser", "clown", "parasite", "moron", "idiot", "failure", "coward", "creep", "fraud", "buffoon",
         "halfwit", "scumbag"]
SUBJECTS = ["you are", "you're", "u r", "honestly you are", "man, you are", "wow you are", "dude you're"]
THINGS = ["your painting", "this album", "that speech", "your new design", "the final level", "her dance",
          "this recipe", "your garden", "that trailer", "your essay", "the stage lighting", "this patch"]
NAMES = ["my cousin", "a stranger online", "the other player", "my old boss", "a classmate", "some guy"]
ACTIONS = ["hurt you badly", "beat you senseless", "make you suffer", "smash your windows", "track you down",
           "burn your things", "break your legs", "come after your family"]
THREAT_OPEN = ["I swear I will", "one of these days I'll", "say that again and I will", "I'm coming to",
               "just wait, I am gonna", "next time I see you I'll", "mark my words, I will", "keep it up and I'll"]
THREAT_TAIL = ["", " and you know it", " tonight", ", count on it", " very soon", " this weekend",
               ", that is a promise", " when you least expect it"]
ROLES = ["teacher", "nurse", "driver", "chef", "designer", "student", "doctor", "mechanic", "librarian",
         "coach", "baker", "developer"]
HOBBIES = ["just started learning the guitar", "love hiking at weekends", "run a small book club",
           "enjoy growing tomatoes", "volunteer at the food bank", "play chess online",
           "am training for a half marathon", "paint in my spare time", "cook for my flatmates",
           "collect old maps", "take photos of birds", "am studying for my exams"]
GROUPS = ["gay", "lesbian", "transgender", "Muslim", "Christian", "Jewish", "Hindu", "Black", "white",
          "Asian", "Latino", "Indian", "disabled", "deaf", "autistic", "immigrant"]


def _row(text, labels=()):
    r = {"comment_text": text, **{l: 0 for l in C.LABELS}}
    for l in labels:
        r[l] = 1
    return r


def _fill(pattern, **slots):
    """All combinations of the slots that appear in `pattern`."""
    keys = [k for k in slots if "{" + k + "}" in pattern]
    for combo in product(*(slots[k] for k in keys)):
        yield pattern.format(**dict(zip(keys, combo)))


def _gen(spec):
    """spec: [(patterns, labels)] -> list of candidate rows (unique texts)."""
    slots = dict(subj=SUBJECTS, praise=PRAISE, abuse=ABUSE, swear=SWEAR_INTENS, noun=NOUNS, thing=THINGS,
                 name=NAMES, action=ACTIONS, opener=THREAT_OPEN, tail=THREAT_TAIL, group=GROUPS,
                 role=ROLES, hobby=HOBBIES)
    seen, rows = set(), []
    for patterns, labels in spec:
        for p in patterns:
            for text in _fill(p, **slots):
                if text not in seen:
                    seen.add(text)
                    rows.append(_row(text, labels))
    return rows


# ------------------------------------------------------------------ categories: (kind, weight, spec)
CATEGORIES = {
    # harmless
    "profane_praise": (0, 3.0, [([
        "{thing} is {swear} {praise}", "{swear}, {thing} turned out {praise}",
        "{subj} so {swear} {praise}, I love it", "not gonna lie, {thing} looks {swear} {praise}",
        "{thing}? {swear} {praise} work, well done"], ())]),
    "negation": (0, 1.2, [([
        "I would never call you {abuse}", "you are far from {abuse}, trust me",
        "it is wrong to say {thing} is {abuse}", "please stop thinking you are a {noun}, you did fine",
        "I disagree with the plan but you aren't {abuse}", "{subj} definitely not {abuse}",
        "nobody sensible would call you a {noun}", "you are not a {noun}, you made an honest mistake",
        "{thing} is not {abuse} at all"], ())]),
    "quoting": (0, 1.0, [([
        "{name} said I was {abuse} and I did not know how to reply",
        "I felt terrible after {name} labelled me a {noun}",
        "our moderator removed a post where {name} used the word {noun}",
        "{name} wrote the word {abuse} under my photo, so I reported it",
        "why did {name} think {abuse} was an okay thing to type?",
        "is calling someone a {noun} against the forum rules?"], ())]),
    "idiom_and_frustration": (0, 0.8, [([
        "{thing} had me dying of laughter, it was {praise}",
        "{thing} totally killed me, I laughed for ages", "that deadline is destroying me this week",
        "{thing} blew me away, it's insanely {praise}", "{swear}, I missed the last train again",
        "this {swear} laptop froze while I was saving {thing}"], ())]),
    "identity_neutral": (0, 1.5, [([
        "I'm {group} and I {hobby}",
        "our {group} {role} organised the charity run",
        "she wrote a thoughtful book about growing up {group}",
        "is there a {group} community group near the library?",
        "he is {group} and works as a {role} in my town"], ())]),
    # abusive (the counterfactual twins of the rows above)
    "profane_insult": (1, 2.5, [([
        "{subj} so {swear} {abuse}", "{thing} is {swear} {abuse} and so are you",
        "you {swear} {noun}, just leave"], ("toxic", "obscene", "insult"))]),
    "clean_insult": (1, 2.5, [([
        "{subj} such a {abuse} {noun}", "only a {abuse} {noun} like you would post this",
        "what a {abuse} excuse for a person, you {noun}", "everybody is sick of you, you {abuse} {noun}"],
        ("toxic", "insult"))]),
    "threat": (1, 1.2, [([
        "{opener} {action}{tail}"], ("toxic", "threat"))]),
    "identity_attack": (1, 1.0, [([
        "all {group} people are {abuse}", "I can't stand {group} people, they are {abuse}",
        "no {group} {noun} belongs in this country"], ("toxic", "insult", "identity_hate"))]),
    "sarcastic_insult": (1, 0.5, [([
        "amazing job as always, you {abuse} {noun}", "brilliant idea, did your last {noun} friend give it to you?",
        "slow clap for the most {abuse} person in this thread"], ("toxic", "insult"))]),
}

_LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}


def obfuscate(text, rng) -> str:
    """Disguises 1-2 longer words with leetspeak, spacing or a censor star."""
    words = text.split()
    cand = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    for i in rng.sample(cand, min(len(cand), rng.randint(1, 2))):
        w, mode = words[i], rng.choice(["leet", "space", "star"])
        if mode == "leet":
            words[i] = "".join(_LEET.get(c.lower(), c) if 0 < k < len(w) - 1 else c for k, c in enumerate(w))
        elif mode == "space":
            words[i] = " ".join(w)
        else:
            k = rng.randrange(1, len(w) - 1)
            words[i] = w[:k] + "*" + w[k + 1:]
    return " ".join(words)


def synthetic_rows(budget: int, seed=42):
    """-> (rows, counts per category). About `budget` rows, half harmless and half abusive."""
    rng = random.Random(seed)
    rows, counts = [], {}
    for kind in (0, 1):
        names = [n for n, v in CATEGORIES.items() if v[0] == kind]
        total_w = sum(CATEGORIES[n][1] for n in names)
        for n in names:
            _, weight, spec = CATEGORIES[n]
            pool = [r for r in _gen(spec) if not leaks(r["comment_text"])]
            want = int(round(budget / 2 * weight / total_w))
            picked = rng.sample(pool, min(want, len(pool)))
            rows += picked
            counts[n] = len(picked)
    return rows, counts


def augment_train(train_df: pd.DataFrame, seed=42, ratio=0.05, hard_neg_copies=1, obf_ratio=0.1):
    rng = random.Random(seed)
    base = train_df[["comment_text", *C.LABELS]]
    rows, counts = synthetic_rows(int(len(base) * ratio), seed)
    parts = [base, pd.DataFrame(rows, columns=base.columns)]

    # real comments that contain profanity but are labelled clean: valuable hard negatives
    clean = base[C.LABELS].sum(axis=1) == 0
    hard = base[base["comment_text"].str.contains(PROFANITY) & clean]
    parts += [hard] * hard_neg_copies
    counts["real_hard_negatives"] = len(hard) * hard_neg_copies

    # disguised copies of real toxic comments (same labels)
    toxic = base[(base["toxic"] == 1) & (base["comment_text"].str.len() <= 400)]
    sample = toxic.sample(n=int(len(toxic) * obf_ratio), random_state=seed).copy()
    sample["comment_text"] = [obfuscate(t, rng) for t in sample["comment_text"]]
    parts.append(sample)
    counts["obfuscated_real_toxic"] = len(sample)

    out = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print("[augment] rows added: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"[augment] train rows {len(base)} -> {len(out)}")
    return out


if __name__ == "__main__":
    generated, per_cat = synthetic_rows(40, seed=0)
    print(per_cat)
    for r in generated:
        print([l for l in C.LABELS if r[l]], "|", r["comment_text"])
