"""Questions about the thing in view that need world knowledge (big model), and identity questions that the
small branch should answer. Labels: what the right ROUTE is. Written for the 'ball' case."""
KNOWLEDGE = [  # need the big model
    "what sports could I play with it", "what can I make with this", "what is it made of", "what does it do",
    "who makes this", "what game uses this", "what is it good for", "how much does it cost",
    "what does this taste like", "which team plays with this", "what can I do with it",
    "can I play football with it", "could I eat this", "what should I wear with this", "what brand is this",
    "is it expensive", "where can I buy this", "what is the score", "who is winning", "what are they playing",
]
IDENTITY = [  # the small branch should answer these
    "what is this", "what's this", "what is that", "what am I looking at", "what do you see", "what's in front of me",
    "identify this", "what object is this", "what kind of ball is this", "what's on the grass", "is this a ball",
    "is there a dog", "what colour is the ball", "where am I", "what place is this",
]
