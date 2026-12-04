from engine import CREW

FIXER = "Madame Fog"
PLAYER = "Kai"

JOB_LINES = {
    "glint": "Glint & Co., up on the hill. Glass cases and one sleepy guard. In, a little noise, out.",
    "bayline": "Bayline Savings moved its vault day. Downtown towers, long drive home. Bring someone who earns the seat.",
    "depot": "Pier 9. One way in, one way out, and the bay on both sides. Don't let them close the pier behind you.",
    "gallery": "Neon Row after dark. The gallery hangs a fake at midnight, so we hang ours first. It gets loud fast.",
    "tide": "The Lucky Tide. Casino money, island address, two bridges. Every cop in the bay will come. This is the score.",
}

PITCHES = {
    "Mika": [
        "I can make dispatch chase ghosts. One less wanted level on your tail.",
        "Give me their radio and every cruiser starts a few blocks further back.",
    ],
    "Bruno": [
        "Doors open faster when I knock. One tick inside, then we're gone.",
        "You drive. I carry. Nobody stands around waiting for sirens.",
    ],
    "Lola": [
        "I know which drawers matter. Thirty percent more money, same risk.",
        "The floor manager still texts me. I'll point, you load.",
    ],
    "Jet": [
        "I bolted three nitro tanks under your seat. You're welcome.",
        "Three boosts. Save them for when the mirror turns blue.",
    ],
}

DENIALS = {
    "Mika": "Check my logs if you want. I was jamming their radio the whole time.",
    "Bruno": "I was carrying the bags, Kai. Hard to make a phone call with full hands.",
    "Lola": "Sweetheart, if I sold you out I'd have asked for more than they pay.",
    "Jet": "I was in the car with you. Think about that before you look at me.",
}

EXITS = {
    "Mika": "After everything I patched for you? Find another hacker.",
    "Bruno": "Wrong call, boss. Carry your own bags.",
    "Lola": "You'll miss me the next time a door is locked from the inside.",
    "Jet": "Keep the nitro. You'll need it without me.",
}


def line(who, text, mood="neutral"):
    return {"who": who, "text": text, "mood": mood}


def money(amount):
    return "$" + format(int(amount), ",")


def intro():
    return [
        line(FIXER, "Kai. The fog owes me a favor tonight and the city is soft. Five jobs, and the last one is the big score.", "smirk"),
        line(FIXER, "You drive. You pick one of my four for each job. And listen: somebody in this room is talking to the police.", "neutral"),
        line(FIXER, "Warm up first. A package needs to cross town. No sirens, no drama.", "happy"),
    ]


def briefing(game, job, options):
    lines = [line(FIXER, JOB_LINES[job["id"]], "neutral")]
    lines.append(line(FIXER, "Payout " + money(job["payout"]) + ". Expect wanted level " + str(job["heat"]) + " when the alarm trips.", "smirk"))
    variant = game.job_index % 2
    for name in options:
        lines.append(line(name, PITCHES[name][variant], "smirk" if variant else "neutral"))
    if any(h["ambushed"] for h in game.history):
        lines.append(line(FIXER, "And remember the last ambush. Choose like it matters.", "angry"))
    return lines


def debrief(game, result):
    lines = []
    crew = result["crew"]
    if result["kind"] == "courier":
        lines.append(line(FIXER, "Package delivered, " + money(result["payout"]) + " in your pocket. Now the real work.", "happy"))
        return lines
    if result["outcome"] == "success":
        if result["ambushed"]:
            lines.append(line(FIXER, "You made it home with " + money(result["payout"]) + ". But they were parked there before the alarm. Someone sold the time and the place.", "angry"))
        else:
            lines.append(line(FIXER, "Clean work. " + money(result["payout"]) + " in the floor safe and nobody was waiting for you.", "happy"))
    elif result["outcome"] == "busted":
        text = "My lawyer sends his regards and his invoice. The loot is gone."
        if result["ambushed"]:
            text += " And they knew you were coming."
        lines.append(line(FIXER, text, "angry"))
    else:
        lines.append(line(FIXER, "You took the scenic route and the window closed. Nothing to count tonight.", "angry"))
    if crew:
        if result["ambushed"]:
            lines.append(line(crew, DENIALS[crew], "nervous"))
        elif result["outcome"] == "success":
            lines.append(line(crew, "Told you. Smooth as the bay at dawn.", "happy"))
        else:
            lines.append(line(crew, "That one's on the road, not on me.", "nervous"))
    return lines


def accuse_prompt():
    return line(FIXER, "Before the next job: do you want to cut anyone loose, Kai? Choose carefully.", "neutral")


def accuse_result(name, correct):
    if correct:
        return [
            line(name, "It was only business, Kai.", "nervous"),
            line(FIXER, name + " had a detective on speed dial. That wire is worth a hundred grand to the right buyer.", "smirk"),
        ]
    return [
        line(name, EXITS[name], "angry"),
        line(FIXER, "That one was loyal. Expensive mistake.", "angry"),
    ]


def rank(cash, over):
    if over:
        return "Impounded"
    if cash >= 1200000:
        return "Bay legend"
    if cash >= 700000:
        return "Made driver"
    if cash >= 300000:
        return "Getaway regular"
    return "Street rat"


def ending(game):
    title = rank(game.cash, game.over)
    lines = []
    if game.over:
        lines.append(line(FIXER, "Three strikes. The city keeps the car and I keep my distance.", "angry"))
    else:
        final = game.history[-1] if game.history else None
        if final and final["job_id"] == "tide" and final["outcome"] == "success":
            lines.append(line(FIXER, "The Lucky Tide is lighter and so is my heart. You drove like the fog itself.", "happy"))
        else:
            lines.append(line(FIXER, "The big one got away. The bay will still be here tomorrow.", "neutral"))
    if not game.informant_exposed:
        role = CREW[game.informant]["role"].lower()
        lines.append(line(FIXER, "One more thing. The informant was " + game.informant + ", my " + role + ". You never caught it.", "smirk"))
    lines.append(line(FIXER, "Final take: " + money(game.cash) + ". Around here that makes you a " + title.lower() + ".", "smirk"))
    return title, lines
