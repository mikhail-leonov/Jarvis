# Jarvis knowledge base
# Jarvis searches these entries before answering every question.
# One entry per paragraph: separate entries with a blank line. Lines starting with # are ignored.
#
# Q/A entries: one or more "Q:" lines + one "A:" line. When your question matches one of
# the Q: lines (all of its key words), Jarvis speaks the A: line directly, word for word,
# without asking the LLM. Add several Q: lines for different ways of asking the same thing.
#
# Plain paragraphs (no Q:/A:) are given to the LLM as facts whenever most of your
# question's key words appear in them; the LLM then answers in its own words.
#
# Add your own entries in another file in this folder (e.g. my-facts.md) or on the
# knowledge page http://<pi-ip>:8766 (saved to added.md). Those files are not in the
# zip, so copying a new version of Jarvis over this folder keeps them.

Q: What color is the Green Wall?
A: Red.

Q: Who are you?
Q: What are you?
Q: What is your name?
A: I'm Jarvis, your home assistant, sir.

Q: Who made you?
Q: Who created you?
A: Mike built me on a Raspberry Pi.

