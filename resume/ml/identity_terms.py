"""
identity_terms.py

Words that say WHO or WHERE someone is, not WHAT they can do. They are
removed from resume text before a "scrubbed" model reads it (see
preprocessing.scrub_identity), so a model cannot use a person's home town,
country or family name as a stand-in for their job.

Why this exists (found 03 Dec 2026): on a real uploaded CV, Logistic
Regression and the Linear SVM switched to ".NET Developer" because of the
words "nepal", "lalitpur" and "kathmandu". The training data had taught
them that "nepal" is strong evidence for Vue.js, Node.js and .NET Developer
(LogReg weight ~13, larger than any skill).

The lists are hand-curated and deliberately incomplete:
- PLACES: Nepal's 77 districts, its larger cities, common Kathmandu-valley
  localities, and countries that commonly appear in CVs.
- SURNAMES: common Nepali family names (the dataset and its users are
  mostly from Nepal).
Employer and school names cannot be listed exhaustively; that limitation is
documented in the README.

Every entry was checked against the skills column of the training data so
that no real skill is removed (see tests_insights.ScrubIdentityTests).
"""

COUNTRIES = {
    "nepal", "india", "china", "bhutan", "bangladesh", "pakistan", "sri lanka",
    "usa", "united states", "america", "uk", "united kingdom", "england",
    "australia", "canada", "germany", "japan", "south korea", "korea",
    "qatar", "dubai", "uae", "united arab emirates", "saudi arabia", "malaysia",
    "singapore",
}

NEPAL_DISTRICTS = {
    # Koshi
    "taplejung", "panchthar", "ilam", "jhapa", "morang", "sunsari", "dhankuta",
    "terhathum", "sankhuwasabha", "bhojpur", "solukhumbu", "okhaldhunga",
    "khotang", "udayapur",
    # Madhesh
    "saptari", "siraha", "dhanusha", "mahottari", "sarlahi", "rautahat", "bara",
    "parsa",
    # Bagmati
    "dolakha", "sindhupalchok", "rasuwa", "dhading", "nuwakot", "kathmandu",
    "bhaktapur", "lalitpur", "kavrepalanchok", "kavre", "ramechhap", "sindhuli",
    "makwanpur", "chitwan",
    # Gandaki
    "gorkha", "manang", "mustang", "myagdi", "kaski", "lamjung", "tanahun",
    "nawalpur", "syangja", "parbat", "baglung",
    # Lumbini
    "rukum", "rolpa", "pyuthan", "gulmi", "arghakhanchi", "palpa", "nawalparasi",
    "rupandehi", "kapilvastu", "kapilbastu", "dang", "banke", "bardiya",
    # Karnali
    "salyan", "surkhet", "dailekh", "jajarkot", "dolpa", "jumla", "kalikot",
    "mugu", "humla",
    # Sudurpashchim
    "bajura", "bajhang", "achham", "doti", "kailali", "kanchanpur", "dadeldhura",
    "baitadi", "darchula",
}

NEPAL_CITIES_AND_LOCALITIES = {
    "pokhara", "biratnagar", "birgunj", "butwal", "dharan", "bharatpur",
    "hetauda", "janakpur", "nepalgunj", "dhangadhi", "itahari", "bhairahawa",
    "siddharthanagar", "damak", "birtamod", "tulsipur", "ghorahi", "kirtipur",
    "banepa", "dhulikhel", "patan", "madhyapur thimi", "thimi", "lumbini",
    # Kathmandu valley localities (common in addresses and college names)
    "baneshwor", "new baneshwor", "koteshwor", "thamel", "pulchowk", "jawalakhel",
    "kupondole", "sanepa", "balkhu", "kalanki", "chabahil", "maharajgunj",
    "baluwatar", "lazimpat", "putalisadak", "bagbazar", "kamaladi", "tinkune",
    "satdobato", "imadol", "gwarko", "tikathali", "budhanilkantha", "thankot",
    "boudha", "jorpati", "gongabu", "balaju", "sitapaila", "swayambhu",
    "dillibazar", "naxal", "durbarmarg", "sinamangal", "kapan", "tokha",
    "chapagaun", "godawari", "lubhu", "kumaripati", "ekantakuna", "dhobighat",
}

SURNAMES = {
    "shrestha", "sharma", "karki", "thapa", "adhikari", "gurung", "tamang", "rai",
    "limbu", "magar", "khadka", "bhandari", "poudel", "paudel", "pokharel",
    "acharya", "joshi", "pandey", "pant", "bhattarai", "koirala", "dahal",
    "ghimire", "regmi", "subedi", "lamichhane", "basnet", "bista", "chhetri",
    "maharjan", "shakya", "bajracharya", "tuladhar", "manandhar", "pradhan",
    "yadav", "rana", "bhatta", "neupane", "aryal", "gautam", "khanal",
    "timilsina", "baral", "rijal", "sapkota", "dhakal", "upreti", "wagle",
    "kafle", "kandel", "devkota", "silwal", "rawal", "malla", "thakuri",
    "kunwar", "budhathoki", "lama", "sherpa", "tharu", "chaudhary", "mahato",
    "jha", "mishra", "karn", "khatri", "rawat", "katuwal", "bhusal", "chapagain",
    "humagain", "sigdel", "kharel", "lamsal", "kc", "singh", "shah",
}

IDENTITY_TERMS = frozenset(COUNTRIES | NEPAL_DISTRICTS | NEPAL_CITIES_AND_LOCALITIES | SURNAMES)
