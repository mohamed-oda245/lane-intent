"""The baseline we are replacing: keyword rules, the way the lane demos work today.

Written to be a fair opponent, not a strawman: every intent gets the words a
person would actually reach for, matching is on normalised tokens and on
substrings for Franco spellings, and a message that matches nothing is
"unclear" rather than forced into a guess.
"""

from .features import normalise

RULES = {
    "greet": ["سلام", "اهلا", "أهلا", "هاي", "hi", "hello", "مرحبا", "صباح", "مساء", "salam", "ahlan", "ازيك", "الو"],
    "book": ["احجز", "أحجز", "حجز", "book", "reserve", "موعد", "appointment"],
    "price": ["بكام", "كام", "سعر", "أسعار", "اسعار", "price", "how much", "بكم", "تمن"],
    "hours": ["امتى", "مواعيد", "ساعات", "hours", "open", "close", "فاتحين", "بتفتحوا", "بتقفلوا"],
    "location": ["فين", "عنوان", "مكان", "location", "address", "where", "فرع", "لوكيشن"],
    "cancel": ["الغي", "ألغي", "الغاء", "إلغاء", "cancel", "أجل", "reschedule", "أغير", "اعدل"],
    "availability": ["فاضي", "فاضية", "متاح", "available", "availability", "أقرب", "slot"],
    "human": ["موظف", "حد", "انسان", "إنسان", "human", "agent", "person", "مسؤول", "أتكلم"],
    "complaint": ["مشكلة", "شكوى", "زعلان", "سيئة", "وحش", "complain", "unacceptable", "مش عاجبني"],
    "services": ["المنيو", "منيو", "خدمات", "باقات", "menu", "services", "بتقدموا", "عندكم"],
    "details": ["اسمي", "رقمي", "my name", "phone", "عددنا", "افراد", "أفراد", "people"],
    "confirm": ["أيوه", "ايوه", "تمام", "ماشي", "yes", "ok", "موافق", "أكيد", "confirm", "sure"],
    "deny": ["لأ", "لا", "no", "مش عايز", "مش دلوقتي", "not now", "مش مناسب"],
    "thanks": ["شكرا", "شكراً", "thanks", "thank", "متشكر", "تسلم", "merci", "ميرسي"],
    "offtopic": ["بوت", "robot", "bot", "جوك", "joke", "الدنيا", "كرة", "weather"],
    "delivery": ["توصيل", "دليفري", "deliver", "delivery"],
    "trial": ["تجربة", "تجريبي", "trial", "أجرب", "اجرب"],
    "budget": ["ميزانية", "ميزانيتي", "budget", "بحدود", "رخيص", "أرخص"],
    "photos": ["صور", "صورة", "photos", "pictures", "فيديو"],
    "stop": ["بلاش", "متبعتليش", "متبعتش", "stop", "unsubscribe", "الغي الرسايل"],
}


def predict(text, threshold=1):
    """Return (intent, score). Score is how many keywords matched."""
    norm = " " + normalise(text) + " "
    best, best_score = "unclear", 0
    for intent, keys in RULES.items():
        score = 0
        for key in keys:
            k = normalise(key)
            if not k:
                continue
            if " " in k:
                if k in norm:
                    score += 2
            elif " " + k in norm or k in norm.split():
                score += 2 if len(k) > 3 else 1
        if score > best_score:
            best, best_score = intent, score
    if best_score < threshold:
        return "unclear", best_score
    return best, best_score
