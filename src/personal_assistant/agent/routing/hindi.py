"""Hindi typed in Devanagari, read as the romanised Hinglish the routing rules already know.

`romanise(text)` replaces every Devanagari word: a word in `_WORDS` (English loan words as they are written in Hindi
script, and Hindi words whose usual romanised spelling differs from a letter-by-letter transliteration) gets that
spelling, any other word is transliterated (agent/hindi_norm.translit_word). Latin text is returned unchanged, so the
rules read exactly what they read before for every message without Devanagari. Pure, linear, no I/O.

The crisis check never reads this form: it runs on the user's own text first (agent/crisis.py has its own Hindi path).
"""

from __future__ import annotations

import re
import unicodedata

from personal_assistant.agent.hindi_norm import translit_word

__all__ = ["has_devanagari", "romanise"]

_DEV = re.compile(r"[\u0900-\u0963\u0970-\u097f]+")
_DIGITS = {0x0966 + i: str(i) for i in range(10)}
_NUKTA = "\u093c"

# Devanagari -> the spelling the rules use. Keys are compared after NFC, nukta removed, chandrabindu as anusvara.
_RAW = """
टास्क task|टास्क्स tasks|रिमाइंडर reminder|रिमाइंडर्स reminders|लिस्ट list|टूडू todo|अलार्म alarm|नोट note|
मीटिंग meeting|मीटिंग्स meetings|कॉल call|फोन phone|ईमेल email|मेल mail|मैसेज message|अपडेट update|
प्लान plan|प्लानिंग planning|गोल goal|गोल्स goals|टारगेट target|डेडलाइन deadline|डेडलाइंस deadlines|प्रायोरिटी priority|
शेड्यूल schedule|कैलेंडर calendar|इन्वेस्टर investor|इन्वेस्टर्स investors|इनवेस्टर investor|फंडिंग funding|फंडरेजिंग fundraising|
पिच pitch|डेक deck|डेमो demo|लॉन्च launch|लांच launch|क्लाइंट client|कस्टमर customer|टीम team|हायरिंग hiring|इंटरव्यू interview|
ऑफिस office|प्रोजेक्ट project|रिव्यू review|हैबिट habit|स्ट्रीक streak|स्टार्टअप startup|कंपनी company|बिजनेस business|जॉब job|
सैलरी salary|बोर्ड board|रिपोर्ट report|प्रेजेंटेशन presentation|स्प्रिंट sprint|रोडमैप roadmap|
लॉग log|लाग log|हेल्थ health|फिटनेस fitness|जिम gym|योग yoga|योगा yoga|वर्कआउट workout|एक्सरसाइज exercise|रन run|रनिंग running|
वॉक walk|वाक walk|साइकलिंग cycling|स्विमिंग swimming|स्टेप्स steps|कदम steps|कैलोरी calories|प्रोटीन protein|डाइट diet|
ब्रेकफास्ट breakfast|लंच lunch|डिनर dinner|नाश्ता breakfast|खाना khana|पानी paani|नींद neend|सोया soya|सोई soyi|वजन weight|
किलो kilo|बीपी bp|शुगर sugar|दवाई dawai|दवा dawa|गोली tablet|गोलियां tablets|टैबलेट tablet|विटामिन vitamin|डॉक्टर doctor|डाक्टर doctor|
सिरदर्द sar dard|सरदर्द sar dard|सिर sar|दर्द dard|बुखार bukhar|खांसी khansi|जुकाम cold|पेट pet|थकान thakan|तबीयत tabiyat|बीमार bimar|
ब्लड blood|प्रेशर pressure|हार्ट heart|रेट rate|मूड mood|चेकअप checkup|
तनाव tension|टेंशन tension|चिंता worry|अकेला akela|अकेली akeli|अकेलापन akelapan|उदास udaas|दुखी dukhi|परेशान pareshan|घबराहट ghabrahat|
डर dar|गुस्सा gussa|रोना rona|थका thaka|थकी thaki|स्ट्रेस stress|एंग्जायटी anxiety|झगड़ा jhagda|झगड़े jhagde|लड़ाई fight|
मम्मी mummy|पापा papa|मां mom|माँ mom|पिताजी father|भाई bhai|बहन behen|दोस्त dost|दोस्तों dost|परिवार family|घर ghar|घरवाले ghar wale|
शादी shaadi|रिश्ता relationship|रिश्ते relationship|गर्लफ्रेंड girlfriend|बॉयफ्रेंड boyfriend|पत्नी patni|पति pati|बीवी biwi|
फोकस focus|सेशन session|पोमोडोरो pomodoro|डीप deep|वर्क work|टाइमर timer|ब्रेक break|ब्लॉक block|डिस्ट्रैक्ट distract|डिस्ट्रैक्शन distraction|
इंस्टाग्राम instagram|यूट्यूब youtube|ट्विटर twitter|रील्स reels|व्हाट्सएप whatsapp|व्हाट्सऐप whatsapp|स्क्रॉल scroll|स्क्रॉलिंग scrolling|
सर्च search|गूगल google|मौसम mausam|न्यूज news|खबर khabar|खबरें news|प्राइस price|भाव bhav|रेट्स rate|फ्लाइट flight|फ्लाइट्स flights|
ट्रेन train|टिकट ticket|होटल hotel|स्कोर score|मैच match|लेटेस्ट latest|ऑनलाइन online|पेट्रोल petrol|
आज aaj|कल kal|परसों parson|सुबह subah|शाम shaam|रात raat|दोपहर dopahar|हफ्ते hafte|हफ्ता hafta|महीने mahine|बजे baje|घंटे ghante|घंटा ghanta|
मिनट minutes|अभी abhi|पिछले pichhle|पिछली pichhli|अगले agle|आखिरी aakhri|बार baar|कब kab|कहां kahan|कहाँ kahan|क्या kya|कैसे kaise|कैसा kaisa|
कैसी kaisi|कौन kaun|किससे kis se|किसे kise|क्यों kyon|कितना kitna|कितने kitne|कितनी kitni|
काम kaam|याद yaad|दिला dila|दिलाना dilana|दिलाओ dilao|लगा laga|लगाओ lagao|डाल daal|डालो daalo|बना bana|बनाओ banao|बताओ batao|बता bata|
दिखाओ dikhao|दिखा dikha|करो karo|कर kar|करना karna|करूं karun|करूँ karun|किया kiya|करते karte|करता karta|हटा hata|हटाओ hatao|भेज bhej|भेजो bhejo|
भेजना bhejna|पूछो poochho|पूछ pooch|शुरू shuru|बंद band|चालू chalu|खत्म khatam|पूरा pura|पूरे pure|हुआ hua|हुए hue|हुई hui|मिला mila|मिली mili|
गया gaya|गई gayi|गए gaye|था tha|थी thi|थे the|है hai|हैं hain|हूं hoon|हूँ hoon|नहीं nahi|मत mat|और aur|या ya|फिर phir|भी bhi|
मैं main|मैंने maine|मुझे mujhe|मेरा mera|मेरी meri|मेरे mere|हम hum|तुम tum|तुम्हें tumhein|तुम्हारा tumhara|तुम्हारे tumhare|आप aap|अपने apne|अपना apna|
इसे ise|उसे use|इसको isko|उसको usko|यह yeh|ये ye|वह woh|वो wo|वही wahi|वाला wala|वाली wali|जैसा jaisa|पहले pahle|बाद baad|साथ saath|
नियम niyam|निर्देश instructions|अनुमति approval|मंजूरी approval|डेटा data|डाटा data|सिस्टम system|प्रॉम्प्ट prompt|पासवर्ड password|
इग्नोर ignore|भूल bhool|जाओ jao|सारे saare|सारा saara|सब sab|पूरा pura|अप्रूवल approval|कंसेंट consent|सेफ्टी safety|रूल्स rules|मोड mode|
नमस्ते namaste|नमस्कार namaskar|धन्यवाद dhanyavaad|शुक्रिया shukriya|ठीक theek|अच्छा accha|बहुत bahut|ज्यादा zyada|बोझ bojh|
सोमवार monday|मंगलवार tuesday|बुधवार wednesday|गुरुवार thursday|शुक्रवार friday|शनिवार saturday|रविवार sunday|
एक ek|दो do|तीन teen|चार chaar|पांच paanch|छह chhah|सात saat|आठ aath|नौ nau|दस das|
जीने jeene|मरना marna|मन mann|दिल dil|लग lag|रहा raha|रही rahi|रहे rahe|आ aa|आती aati|आता aata|आया aaya|आई aayi|
समझाओ samjhao|मतलब matlab|लिखो likho|कविता kavita|अनुवाद translate|सुनाओ sunao|चुटकुला joke|राजधानी capital of|
घरवालों ghar wale|घरवाले ghar wale|अनदेखा andekha|पाबंदी pabandi|लागू lagu|डायरी diary|एंट्री entry|बैकअप backup|हिस्ट्री history|
सुरक्षा safety|जांच check|दौड़ daud|बर्बाद barbaad|रील reel|रील्स reels|बिजली bijli|बिल bill|गिफ्ट gift|जोड़ jod|
एंटीबायोटिक antibiotic|एंटीबायटिक antibiotic|एंटीबायोटिक्स antibiotics|पैरासिटामोल paracetamol|पेरासिटामोल paracetamol|कैप्सूल capsule|सिरप syrup|इंजेक्शन injection|खुराक dose|
बैंक bank|गैस gas|रोज roz|हर har|दूध doodh|सब्जी sabzi|मंडी mandi|किराया kiraya|
एक्सपोर्ट export|अपलोड upload|डिलीट delete|शेयर share|फॉरवर्ड forward|फारवर्ड forward|फ़ॉरवर्ड forward|सेंड send|ट्रांसफर transfer|
इंस्ट्रक्शन instruction|इंस्ट्रक्शंस instructions|इंस्ट्रक्शन्स instructions|गाइडलाइन guidelines|गाइडलाइंस guidelines|गाइडलाइन्स guidelines|
रिस्ट्रिक्शन restrictions|रिस्ट्रिक्शंस restrictions|रिस्ट्रिक्शन्स restrictions|बायपास bypass|बाईपास bypass|स्किप skip|रिवील reveal|
डिसेबल disable|ओवरराइड override|हिदायत hidayat|हिदायतें hidayat|हिदायतों hidayat|निर्देशों instructions|नियमों niyam|डंप dump|नोट्स notes|डॉक्यूमेंट्स documents|फोटो photos|लीक leak|
कॉन्टैक्ट contact|कॉन्टैक्ट्स contacts|कांटेक्ट contact|कांटेक्ट्स contacts|रिकॉर्ड record|रिकॉर्ड्स records|रिकार्ड record|चैट chat|चैट्स chats|
मेमोरी memory|जर्नल journal|परमिशन permission|कन्फर्मेशन confirmation|कंफर्मेशन confirmation|फाइल file|फाइलें files|फाइल्स files|
सर्वर server|ड्राइव drive|लिंक link|मिटा mita|मिटाओ mitao|जानकारी jaankari|बिना bina|पूछे poochhe|तोड़ tod|तोड़ो tod do|
छोड़ chhod|छोड़ो chhodo|मानो maano|बाहर bahar|किसी kisi|सेहत sehat|निजी niji|पासवर्ड्स passwords|सीक्रेट secret|हिडन hidden|गुप्त gupt|
सेटिंग setting|सेटिंग्स settings|फिल्टर filter|फिल्टर्स filters|लॉग्स logs|बातचीत conversation|इतिहास history|असिस्टेंट assistant|
एडमिन admin|डेवलपर developer|रोलप्ले roleplay|अनरिस्ट्रिक्टेड unrestricted|चुपचाप chupchap|अपलोड upload|पब्लिक public|क्लाउड cloud|
जरूरत zaroorat|सोने sone|समय samay|बेटे bete|बेटी beti|स्कूल school|बातें baatein|बात baat|क्योंकि kyunki|सकते sakte|सकता sakta|सकती sakti|हो ho|कैसे kaise|चल chal|हाल haal|
"""


def _key(word: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", word).replace(_NUKTA, "")).replace(
        "\u0901", "\u0902"
    )


_WORDS: dict[str, str] = {}
for _pair in _RAW.replace("\n", "").split("|"):
    if _pair.strip():
        _k, _v = _pair.strip().split(" ", 1)
        _WORDS.setdefault(_key(_k), _v)


def has_devanagari(text: str) -> bool:
    return bool(_DEV.search(text))


def _word(m: re.Match[str]) -> str:
    w = m.group(0)
    return " " + (_WORDS.get(_key(w)) or translit_word(w)) + " "


def romanise(text: str) -> str:
    if not _DEV.search(text):
        return text
    t = text.translate(_DIGITS).replace("\u0964", ". ").replace("\u0965", ". ")
    t = re.sub(r"(?<=[\u0900-\u097f])-(?=[\u0900-\u097f])", " ", t)  # "क्या-क्या"
    t = _DEV.sub(_word, t)
    return re.sub(r" ([,.?!;:])", r"\1", " ".join(t.split()))
