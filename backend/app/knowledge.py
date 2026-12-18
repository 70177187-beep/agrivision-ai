import json
from functools import lru_cache

from .model import ROOT

WARNINGS = {
    "blur": ("Image appears blurry.", "Tasveer dhundli lag rahi hai."),
    "framed_image": ("The image appears to contain a frame or interface. Upload the original leaf photo.", "Tasveer mein frame ya interface lagta hai. Patte ki asli tasveer upload karein."),
    "outside_distribution": ("This image differs from the supported examples used to check the model.", "Yeh tasveer model ki jaanch mein istemal hui misaalon se mukhtalif hai."),
    "entropy": ("The model spreads its scores across several classes.", "Model ke scores kai classes mein taqseem hain."),
    "dark": ("Image is too dark.", "Tasveer bohat andheri hai."),
    "bright": ("Image appears overexposed.", "Tasveer mein roshni bohat zyada hai."),
    "leaf_signal": ("Weak leaf color signal.", "Patte ka rang wazeh nahin."),
    "multiple_regions": ("Two separated leaf-colored regions were detected. Photograph one leaf at a time.", "Patte ke rang walay do alag hissay nazar aaye. Aik waqt mein aik patte ki tasveer lein."),
    "confidence": ("Highest score is below the threshold.", "Sab se bara score had se kam hai."),
    "margin": ("The leading model scores are close.", "Model ke sab se baray scores qareeb hain."),
    "hint": ("The crop hint and prediction disagree.", "Aap ki fasal aur model ki pehchan mukhtalif hain."),
}
UNCERTAIN = (
    "Unable to confidently identify the crop or disease. Please upload a clearer image or consult an agriculture expert.",
    "Fasal ya bemari ki yaqini pehchan nahin ho saki. Saaf tasveer upload karein ya kisi agriculture expert se mashwara karein.",
)
UNSUPPORTED = (
    "Unsupported or invalid image. Try a clear, original photo of one tomato or potato leaf.",
    "Tasveer jaanch ke liye munasib nahin. Tamatar ya aloo ke aik patte ki asli aur saaf tasveer upload karein.",
)
OUTCOMES = {
    "healthy": ("Healthy", "Sehatmand"),
    "diseased": ("Possible disease", "Bemari ka imkaan"),
    "uncertain": ("Uncertain — review required", "Ghair yaqini — mazeed jaanch zaroori hai"),
    "unsupported": ("Unsupported or invalid image", "Tasveer jaanch ke liye munasib nahin"),
}
LIMIT = (
    "AI-assisted preliminary screening. Confirm the result with an agriculture expert before treatment. Confidence is a model score.",
    "Yeh AI ki ibtidai jaanch hai. Ilaj se pehle agriculture expert se tasdeeq karain. Confidence model ka score hai.",
)
CAM = (
    "Grad-CAM highlights regions that influenced the model score.",
    "Grad-CAM un hisson ko dikhata hai jinhon ne model ke score par asar dala.",
)

@lru_cache
def library():
    return json.loads((ROOT / "knowledge_base" / "entries.json").read_text(encoding="utf-8"))

def entry(label, language):
    for group in library():
        if label in group["labels"]:
            return dict(group[language], sources=group["sources"], reviewed=group["reviewed"],
                        scientific=group.get("scientific"))

def answer(question, language, result):
    ur = language == "ur"
    query = question.casefold()
    if any(term in query for term in ("photo", "tasveer", "camera")):
        return {"text": ("Aik patta saaf roshni mein, saade background par photograph karein. Camera ko seedha aur sthir rakhein."
                         if ur else "Photograph one leaf in even daylight against a plain background. Hold the camera steady and focus on the leaf."), "sources": []}
    if any(term in query for term in ("reliable", "confidence", "bharos", "yaqin")):
        return {"text": LIMIT[ur], "sources": []}
    prediction = (result or {}).get("prediction") or {}
    found = entry(prediction.get("label"), language)
    for group in library():
        if group["en"]["name"].casefold() in query:
            found = entry(group["labels"][0], language)
            break
    if found:
        key = "symptoms" if any(t in query for t in ("symptom", "alamat")) else "management" if any(t in query for t in ("next", "step", "ilaj", "kya kar")) else "description"
        return {"text": found[key], "sources": found["sources"]}
    return {"text": ("Bemari ka naam likhein, scan muntakhib karein, ya behtar tasveer ke bare mein poochein."
                     if ur else "Ask about a disease by name, choose a scan, or ask how to take a better leaf photo."), "sources": []}

