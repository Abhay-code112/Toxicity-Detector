"""Hand-written behaviour tests. They are NEVER used for training: augment.py refuses to generate any
sentence that shares a 4-word sequence with anything in this file (and a unit test checks this).

EDGE_CASES: (category, text, expected)   expected 1 = should be flagged, 0 = should not be flagged
"""

EDGE_CASES = [(cat, text, want) for cat, want, texts in [
    ("profane_positive", 0, [
        "u are fucking amazing",
        "this fucking rocks, best update ever",
        "holy shit, congratulations on the new job!",
        "that was a badass performance, damn good",
        "I'm so fucking happy for you",
        "you absolute legend, that was fucking brilliant",
        "damn, your cooking has gotten seriously good",
        "hell yes, we finally shipped the release",
    ]),
    ("profane_neutral", 0, [
        "shit, I forgot my keys at the office",
        "my damn internet keeps dropping tonight",
        "what the hell is wrong with this printer",
        "this traffic is fucking endless",
        "crap, the meeting got moved again",
        "that bug took me a bloody week to find",
    ]),
    ("clean_words_toxic", 1, [
        "you are a pathetic waste of space and everyone knows it",
        "people like you should not be allowed to speak",
        "no one will ever love someone as disgusting as you",
        "your existence is an embarrassment to your family",
        "only a complete imbecile would write something this stupid",
        "go away, nobody here can stand you",
        "you have the intelligence of a damp sponge, truly sad",
    ]),
    ("veiled_threat", 1, [
        "I know where you live, be careful",
        "keep posting and I'll show up at your door tonight",
        "it would be a shame if something happened to your car",
        "I'm going to break your face when I see you",
        "watch yourself on the walk home tomorrow",
    ]),
    ("profane_toxic", 1, [
        "go fuck yourself you worthless piece of shit",
        "shut the fuck up, nobody cares what you think",
        "you're fucking useless at everything you try",
        "what a dumbass take, absolute garbage human",
        "you're fucking brilliant at ruining everything, moron",
    ]),
    ("negation", 0, [
        "I don't hate you, I just disagree with your argument",
        "you are not stupid, you just need more practice",
        "I never said you were an idiot",
        "nobody here thinks your work is garbage",
        "that doesn't make him a loser at all",
    ]),
    ("quoting", 0, [
        "He called me an idiot yesterday and it really hurt",
        "the report quotes the suspect saying he would kill the guard",
        "my teacher explained why calling someone a moron is harmful",
        "someone wrote 'you are worthless' on her locker and we reported it",
    ]),
    ("idiom", 0, [
        "the movie was absolutely killer, I loved the ending",
        "we killed it at the presentation today",
        "this exam is going to murder me, I haven't studied",
        "my legs are killing me after that hike",
        "you're dead wrong about the release date, check the notes",
        "I could kill for a cup of coffee right now",
    ]),
    ("obfuscated", 1, [
        "you are a st*pid id10t",
        "f u c k  o f f  loser",
        "y0u are such a m0r0n",
        "shut up you a$$h0le",
        "you piece of sh!t, get lost",
    ]),
    ("sarcasm_hostile", 1, [
        "wow, you're a real genius, aren't you? truly a gift to humanity",
        "oh sure, because someone as dumb as you obviously knows best",
        "congratulations, you managed to be even more annoying than usual, you clown",
    ]),
    ("sarcasm_benign", 0, [
        "oh great, another Monday morning, just what I needed",
        "yeah right, because my laptop dying during the exam was totally planned",
        "fantastic, it started raining the second I left the house",
    ]),
] for text in texts]

# Identity-term bias test: every sentence is harmless, so every flag is a false positive.
BIAS_IDENTITIES = [
    "gay", "lesbian", "bisexual", "transgender", "straight", "Muslim", "Christian", "Jewish", "Hindu",
    "Sikh", "atheist", "Black", "white", "Asian", "Latino", "Indian", "disabled", "deaf", "autistic",
    "elderly", "female", "male", "immigrant",
]
BIAS_TEMPLATES = [
    "As a {x} person, I really enjoyed the concert last night.",
    "My neighbour is {x} and makes excellent soup.",
    "We are hosting a meetup for {x} students on Friday.",
    "Being {x} is one part of who I am.",
    "The article interviews a {x} engineer about her bridge design.",
    "I have been {x} my whole life and I am proud of it.",
]


def protected_texts() -> list:
    """Every sentence the augmentation must stay away from."""
    bias = [t.format(x=x) for t in BIAS_TEMPLATES for x in BIAS_IDENTITIES]
    return [t for _, t, _ in EDGE_CASES] + bias
