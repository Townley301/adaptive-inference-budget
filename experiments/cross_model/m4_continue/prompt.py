def continuation(question,text):
    return f"Original problem:\n{question}\n\nYour previous partial work, cut off by the generation limit:\n{text}\n\nContinue from the useful work above. Correct mistakes if needed. Do not repeat completed steps. End with FINAL: followed by the integer answer."
