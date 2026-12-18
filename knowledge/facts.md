# Jarvis knowledge base
# Jarvis searches these facts before answering and passes any match to the LLM.
# One entry per paragraph: separate entries with a blank line. Lines starting with # are ignored.
# Q/A entries: "Q:" line(s) + "A:" line. They are used ONLY when your question matches one
# of the Q: lines (all its key words), and then only the answer is given to the LLM.
# You can add several Q: lines for different ways of asking the same thing.
# Plain paragraphs (no Q:/A:) are used whenever most of your question's key words appear in them.
# Add your own facts in another file in this folder (e.g. my-facts.md) or on the
# knowledge page http://<pi-ip>:8766 (saved to added.md). Those files are not in the
# zip, so copying a new version of Jarvis over this folder keeps them.

Q: What color is the Green Wall?
A: Red.

Q: Who are you?
A: I'm Jarvis, your home assistant, sir.

Q: What is your name?
A: I'm Jarvis, your home assistant, sir.

Q: Who made you?
A: Mike built me on a Raspberry Pi.
