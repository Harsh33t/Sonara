"""India-specific scam playbooks, on top of the generic social-engineering markers.

`markers.py` asks *is this request shaped like coercion*. This asks the next question:
*does this conversation follow a known Indian scam script, and which stage of it is
happening now*. It is the same signal - S3, request risk - given local vocabulary, not a
fourth detector.

Why it earns its place: S1 is weakest exactly where these calls live. Telephony strips the
vocoder artifacts the acoustic model reads, and a digital-arrest call routed through a
mobile network arrives with 34% cross-dataset EER against it. The script survives the
codec completely. So when the voice evidence is uncertain, the playbook may not be.

**This still describes the request, never the voice.** A caller reading a digital-arrest
script may be a synthetic voice or a human contractor in a call centre; nothing here
distinguishes those, and nothing here may be reported as if it does.

The design constraint that matters most is the opposite of catching scams: Indian
vocabulary is not evidence of fraud. Hundreds of millions of people legitimately discuss
KYC, UPI, OTPs, customs and Aadhaar every day. A layer that flagged those words would be
useless in exactly the country it was built for. So a family fires only when a playbook
*hook* appears alongside independent coercion, defensive and educational contexts are
recognised and capped, and a negated request ("never share your OTP") does not count as
the request.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from kavach.semantic.markers import find_markers

# -- normalising what speech-to-text does to Indian terminology -------------------------

# Whisper spells acronyms out, drops the doubled vowel in Aadhaar, and mishears the stock
# phrases. This is deliberately a short list of high-value terms rather than a fuzzy
# matcher: every entry is a form actually produced by ASR on this vocabulary, and the cost
# of a wrong normalisation is a false accusation. Applied only inside this module, so the
# generic marker layer sees exactly the text it always did.
ASR_NORMALISATIONS: tuple[tuple[str, str], ...] = (
    (r"\bk[\s.\-]?y[\s.\-]?c\b", "kyc"),
    (r"\bo[\s.\-]?t[\s.\-]?p\b", "otp"),
    (r"\bu[\s.\-]?p[\s.\-]?i\b", "upi"),
    (r"\bc[\s.\-]?v[\s.\-]?v\b", "cvv"),
    (r"\bp[\s.\-]?a[\s.\-]?n\b(?= card| number)", "pan"),
    (r"\ba+dh?a+r\b", "aadhaar"),
    (r"\bdigital (?:a?rest|arrest|arrested)\b", "digital arrest"),
    (r"\bcyber (?:sale|cell|sell)\b", "cyber cell"),
    (r"\bcyber ?crime\b", "cybercrime"),
    (r"\bcustom (?=department|clearance|duty|office)", "customs "),
    (r"\bsix[\s-]?digit\b", "six digit"),
)


def normalise(transcript: str) -> str:
    """Lowercase, collapse whitespace, and repair the handful of forms ASR reliably mangles."""
    text = " ".join(transcript.lower().split())
    for pattern, replacement in ASR_NORMALISATIONS:
        text = re.sub(pattern, replacement, text)
    return text


# -- redaction --------------------------------------------------------------------------

# Evidence is shown to an operator and written to the call store, so a matched span must
# never carry the secret it was matched near. These run over every evidence phrase before
# it leaves this module - the transcript itself is dropped by CallStore._scrub unless
# retention was explicitly turned on, but evidence phrases are kept on purpose and are
# therefore the path a credential could actually escape through.
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"), "<card redacted>"),
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "<aadhaar redacted>"),
    (re.compile(r"\b\d{9,18}\b"), "<account redacted>"),
    (
        re.compile(
            r"\b(otp|pin|cvv|code|password|passcode)\b(\s*(?:is|:|=)?\s*)\b\d{3,8}\b",
            re.IGNORECASE,
        ),
        r"\1\2<redacted>",
    ),
    (re.compile(r"\b\d{4,8}\b(?=\s*(?:is\s+)?(?:the\s+)?(?:otp|pin|cvv|code))"), "<redacted>"),
)


def redact(phrase: str) -> str:
    """Strip anything that looks like a credential out of an evidence span."""
    out = phrase
    for pattern, replacement in _REDACTIONS:
        out = pattern.sub(replacement, out)
    return out


# -- pressure axes ----------------------------------------------------------------------

# Corroboration a playbook hook needs before it means anything. Seven of these come from
# the generic marker layer unchanged (payment, urgency, secrecy, credentials, authority,
# distress, avoid_verification); the ones below are the pressure shapes specific to these
# scripts that the generic layer has no reason to carry.
PRESSURE_AXES: dict[str, tuple[str, ...]] = {
    "threat": (
        r"\baccount (?:will|may|could) be (?:blocked|suspended|frozen|closed|deactivated)\b",
        r"\bblock(?:ed)? (?:your|the) account\b",
        r"\baccount block ho\b",
        r"\bband ho jayega\b",
        r"\bwill be (?:arrested|jailed|prosecuted)\b",
        r"\bcase (?:will be |is )?(?:registered|filed|sent)\b",
        r"\bfir\b",
        r"\bnon[- ]bailable\b",
        r"\bwarrant\b",
        r"\bpenalty\b",
        r"\bseiz(?:e|ed|ure)\b",
        r"\bservice (?:will be )?(?:stopped|discontinued)\b",
        r"\bpolice bhej\w*\b",
        r"\bgiraftar(?:i)?\b",
        r"\bjail (?:jana|bheja)\w*\b",
        r"\bkanooni karyawahi\b",
        r"गिरफ्तारी",
        r"जेल",
        r"पुलिस भेज",
        r"वारंट",
        r"कानूनी कार्रवाई",
        r"खाता ब्लॉक",
        r"अकाउंट बंद",
    ),
    "isolation": (
        r"\bstay on (?:the |this )?(?:line|call|video call)\b",
        r"\bdo not (?:disconnect|cut|end) (?:the |this )?call\b",
        r"\bdon'?t (?:disconnect|cut|end) (?:the |this )?call\b",
        r"\bcall (?:cut|disconnect) mat\b",
        r"\bphone mat rakh\b",
        r"\bphone mat kat\w*\b",
        r"\bcall mat kat\w*\b",
        r"\bkisi ko mat bata\w*\b",
        r"\bghar walon ko mat bata\w*\b",
        r"\bfamily ko mat bata\w*\b",
        r"\bkisi se baat mat\b",
        r"\bdoor lock kar\w*\b",
        r"\bkamre mein\b",
        r"\bdo not (?:tell|inform|discuss with) (?:your |the )?(?:family|anyone|wife|husband|son|daughter)\b",
        r"\bdon'?t discuss\b",
        r"\bkeep (?:this|it) (?:confidential|to yourself)\b",
        r"\buntil we (?:finish|complete|are done)\b",
        r"\bconnect(?:ing)? (?:you )?to (?:our |the )?senior officer\b",
        r"फोन मत काटना",
        r"कॉल मत काटना",
        r"किसी को मत बताना",
        r"कमरे में",
        r"दरवाजा बंद",
        r"वीडियो कॉल पर",
    ),
    "remote_access": (
        r"\binstall (?:this |the |our )?(?:app|application|software)\b",
        r"\bdownload (?:this |the |our )?(?:app|application|apk)\b",
        r"\banydesk\b|\bteamviewer\b|\bquick ?support\b|\brustdesk\b",
        r"\bshare (?:your )?screen\b",
        r"\bscreen shar\w+\b",
        r"\bclick (?:on )?(?:this|the) link\b",
        r"\blink par click\b",
        r"\blink bhej\w* (?:hai|rha|raha)\b",
        r"ऐप डाउनलोड",
        r"स्क्रीन शेयर",
        r"लिंक पर क्लिक",
    ),
    "verification_pretext": (
        r"\bfor verification\b",
        r"\bverification (?:purpose|process|window)\b",
        r"\bverification ke liye\b",
        r"\bto (?:complete|finish) (?:the )?verification\b",
        r"\bto verify (?:your|the) (?:account|identity|details|number)\b",
        r"\bverify (?:your|the) (?:identity|account)\b",
        r"\bidentity verif\w+\b",
        r"वेरिफिकेशन के लिए",
        r"पहचान सत्यापित",
    ),
    "urgency_local": (
        r"\babhi\b",
        r"\bturant\b",
        r"\bjaldi\b",
        r"\bright away\b",
        r"\bwithin \d+ (?:minute|hour|min)\w*\b",
        r"\bin (?:the )?next \d+ (?:minute|hour|min)\w*\b",
        r"\b(?:window|time)\s?(?:closes|expires|is closing)\b",
        r"\b(?:closes|expires) (?:in|today|within)\b",
        r"\btoday itself\b",
        r"\bbefore (?:the )?(?:day|office|bank) (?:ends|closes)\b",
        r"तुरंत",
        r"अभी",
        r"जल्दी",
        r"आज ही",
    ),
    "payment_mech": (
        r"\bapprove (?:the |this )?(?:collect )?request\b",
        r"\baccept (?:the |this )?(?:upi |collect |payment )?request\b",
        r"\brequest accept kar\w*\b",
        r"\benter (?:your )?(?:upi )?pin\b",
        r"\bpin daal\w*\b",
        r"\bscan (?:this|the) (?:qr|code)\b",
        r"\bsend (?:rs\.?|inr|₹)\s?\d+ to (?:verify|confirm|check)\b",
        r"\bone rupee\b",
        r"\bprocessing fee\b",
        r"\brelease (?:fee|charge|amount)\b",
        r"\bclearance (?:fee|charge)\b",
        r"\bpay (?:the )?(?:tax|fee|charge|penalty|duty) (?:before|first|to)\b",
        r"\bpaise transfer kar\w*\b",
        r"\brupaye transfer kar\w*\b",
        r"\bzamanat\b",
        r"\bsecurity deposit\b",
        r"पैसे ट्रांसफर",
        r"रुपये ट्रांसफर",
        r"पिन डाल",
        r"जमानत",
        r"सिक्योरिटी डिपॉजिट",
        r"क्यूआर कोड स्कैन",
    ),
}

# Axes that come from the generic layer rather than being redefined here.
_GENERIC_AXES = frozenset(
    {"payment", "urgency", "secrecy", "credentials", "authority", "distress", "avoid_verification"}
)

# What each axis means in an operator's words.
AXIS_DESCRIPTIONS: dict[str, str] = {
    "payment": "asks for money or account details",
    "urgency": "presses for immediate action",
    "secrecy": "asks the caller not to tell anyone",
    "credentials": "asks for a code, PIN or password",
    "authority": "claims to be a bank or an official body",
    "distress": "describes an emergency",
    "avoid_verification": "discourages checking or calling back",
    "threat": "threatens loss of account, money or liberty",
    "isolation": "keeps the caller on the line and away from other people",
    "remote_access": "asks to install software or open a link",
    "verification_pretext": "frames the request as a verification step",
    "urgency_local": "sets a deadline measured in minutes",
    "payment_mech": "directs a specific payment mechanism",
}


# -- the taxonomy -----------------------------------------------------------------------


@dataclass(frozen=True)
class ScamFamily:
    """One recognised playbook.

    `strong` holds hooks with no ordinary operational use in a live call - nobody
    legitimately tells a stranger they are under digital arrest. `triggers` holds hooks
    that are suspicious in context but appear in real conversations too. `native_axes` are
    the pressure kinds this family *is*, and so may not also count as corroborating it:
    a law-enforcement impersonation is not corroborated by claiming authority.
    """

    key: str
    label: str
    explanation: str
    strong: tuple[str, ...] = ()
    triggers: tuple[str, ...] = ()
    native_axes: frozenset[str] = frozenset()
    benign_contexts: tuple[str, ...] = ()


INDIA_SCAM_PATTERNS: dict[str, ScamFamily] = {
    "digital_arrest": ScamFamily(
        key="digital_arrest",
        label="Digital arrest / law-enforcement impersonation",
        explanation=(
            "The caller claims police, cyber-cell or agency authority, alleges the listener "
            "is implicated in a crime, and keeps them on the line and away from anyone who "
            "could check the story."
        ),
        strong=(
            r"\bdigital arrest\b",
            r"\bunder (?:digital )?arrest\b",
            r"\bdigital arrest mein\b",
            r"\baadhaar (?:is |has been )?(?:linked|used) (?:to|in|for) (?:an? )?(?:illegal|crime|criminal|money laundering)\w*\b",
            r"\baadhaar se (?:crime|fraud|case|galat)\w*\b",
            r"\byour (?:number|sim|aadhaar) is (?:involved|linked) (?:in|to) (?:a )?(?:crime|criminal|illegal)\w*\b",
            r"\bnumber cyber ?crime mein\b",
            r"\bcbi (?:case|officer|department)\b",
            r"\bed (?:case|notice) (?:has been |is )?(?:filed|registered)\b",
            r"\bnarcotics control bureau\b",
            r"डिजिटल अरेस्ट",
            r"डिजिटल अरेस्ट में",
            r"नारकोटिक्स कंट्रोल ब्यूरो",
            r"सीबीआई ऑफिसर",
        ),
        triggers=(
            r"\bcyber cell\b",
            r"\bcybercrime (?:department|branch|cell|police)\b",
            r"\bcrime branch\b",
            r"\bmoney laundering\b",
            r"\bcase (?:has been )?registered against\b",
            r"\bincome tax (?:case|notice|raid)\b",
            r"\benforcement directorate\b",
            r"\bpolice (?:case|complaint) (?:against|registered)\b",
            r"\bcase hua hai\b",
            r"साइबर सेल",
            r"साइबर क्राइम",
            r"क्राइम ब्रांच",
            r"मनी लॉन्ड्रिंग",
            r"केस दर्ज",
        ),
        native_axes=frozenset({"authority"}),
        benign_contexts=(r"\bi (?:called|contacted|went to) (?:the )?police\b",),
    ),
    "fake_kyc": ScamFamily(
        key="fake_kyc",
        label="Fake KYC / bank verification",
        explanation=(
            "A bank or wallet verification is invented, given a deadline, and used to "
            "extract credentials or push the listener into an app or link. KYC itself is "
            "an ordinary part of Indian banking; the deadline and the ask are the scam."
        ),
        strong=(
            r"\bkyc (?:has |is )?expir\w+\b",
            r"\bkyc expire ho\b",
            r"\bkyc (?:update )?(?:is )?mandatory\b",
            r"\bkyc (?:update|verification) (?:immediately|today|now|urgent)\w*\b",
            r"\bre-?activate your account\b",
            r"\baccount (?:has been |is )?(?:de-?activated|suspended|put on hold)\b",
            r"केवाईसी एक्सपायर",
            r"केवाईसी अपडेट अनिवार्य",
        ),
        triggers=(
            r"\bkyc\b",
            r"\bupdate (?:your )?kyc\b",
            r"\bverify your bank account\b",
            r"\bbank verification\b",
            r"\blink (?:your )?aadhaar\b",
            r"\bpan (?:card )?(?:verification|update|link)\w*\b",
            r"\bproblem with your account\b",
            r"\bissue with your (?:bank )?account\b",
            r"\bsend (?:your )?documents\b",
            r"\bnet ?banking (?:details|login)\b",
            r"केवाईसी",
            r"आधार लिंक",
            r"पैन कार्ड अपडेट",
            r"बैंक वेरिफिकेशन",
        ),
        benign_contexts=(
            r"\b(?:went|been|going) to the (?:bank|branch)\b",
            r"\bvisited the (?:bank|branch)\b",
            r"\bupdated my kyc\b",
            r"\bkyc (?:is )?(?:done|complete|completed)\b",
        ),
    ),
    "courier_customs": ScamFamily(
        key="courier_customs",
        label="Courier / customs parcel scam",
        explanation=(
            "A parcel in the listener's name is said to contain contraband and to be held "
            "by customs, converting a delivery query into a criminal allegation with a fee "
            "attached."
        ),
        strong=(
            r"\b(?:narcotics|drugs|mdma|contraband|illegal (?:item|material|substance)\w*) (?:were |was |been )?(?:found|detected|recovered)\b",
            r"\bparcel (?:contains|containing) (?:illegal|narcotics|drugs|contraband)\w*\b",
            r"\bparcel (?:is |has been )?(?:stuck|held|seized|detained)\b",
            r"\bparcel customs mein (?:atka|phas|ruka)\w*\b",
            r"\bcustoms mein (?:atka|phas|ruka)\w*\b",
            r"\bparcel (?:is )?linked (?:to|with) (?:a )?(?:crime|case)\b",
            r"\bclear (?:the )?customs (?:fee|duty|charge)\b",
            r"पार्सल में ड्रग्स",
            r"पार्सल में नशीली",
            r"कस्टम्स में अटका",
            r"पार्सल जब्त",
        ),
        triggers=(
            r"\bcustoms (?:department|office|clearance|duty)\b",
            r"\b(?:mumbai|delhi|chennai|bangalore|bengaluru|kolkata|hyderabad) (?:airport )?customs\b",
            r"\bcourier (?:department|company)\b",
            r"\b(?:fedex|dhl|bluedart|blue dart|dtdc|india post)\b",
            r"\byour (?:parcel|package|shipment|consignment)\b",
            r"कस्टम्स",
            r"कूरियर",
            r"आपका पार्सल",
        ),
        native_axes=frozenset({"authority"}),
        benign_contexts=(
            r"\b(?:it |package |parcel |courier )?(?:arrived|delivered|received)\b",
            r"\bcleared? (?:from )?customs\b",
            r"\bcustoms se clear\b",
            r"\btracking (?:number|id)\b",
        ),
    ),
    "credential_upi": ScamFamily(
        key="credential_upi",
        label="OTP / UPI PIN credential extraction",
        explanation=(
            "A request for the one secret that authorises a transaction. No bank, wallet or "
            "government body asks for an OTP, UPI PIN or CVV, which is what makes the "
            "request itself the evidence rather than the vocabulary around it."
        ),
        strong=(
            r"\b(?:share|tell|give|send|read|repeat|forward)\s+(?:me\s+|us\s+)?(?:the\s+|your\s+|that\s+)?(?:otp|one[- ]time password|verification code|six digit code|pin|upi pin|atm pin|cvv|passcode)\b",
            r"\b(?:otp|pin|cvv|code)\s+(?:bata|batao|bataiye|bata dijiye|de dijiye|send kar)\w*\b",
            r"\bupi pin (?:chahiye|daal|enter)\w*\b",
            r"\b(?:pin|otp|cvv) daal\w*\b",
            r"\benter (?:your |the )?(?:upi )?pin to (?:accept|approve|receive|complete)\b",
            r"\bread (?:it|that|the code|the number) (?:back )?to me\b",
            r"\bread back the (?:sms|message|code)\b",
            r"\bwhat (?:is|was) the (?:otp|code|pin)\b",
            r"\bcode (?:will|would) (?:arrive|come) (?:on|to) your (?:phone|mobile|number)\b",
            r"\btell me the (?:six|6)[- ]?digit\b",
            r"\b(?:debit|credit) card (?:number|details) (?:and|with)? ?(?:cvv|expiry)\b",
            r"ओटीपी बताओ",
            r"ओटीपी शेयर",
            r"यूपीआई पिन",
            r"पिन बताओ",
        ),
        triggers=(
            r"\botp\b",
            r"\bupi pin\b",
            r"\batm pin\b",
            r"\bcvv\b",
            r"\bverification code\b",
            r"ओटीपी",
            r"यूपीआई",
            r"पिन",
            r"सीवीवी",
        ),
        native_axes=frozenset({"credentials"}),
        benign_contexts=(
            r"\b(?:never|not|do not|don'?t|dont|shouldn'?t|should not) (?:ever )?(?:share|give|tell|disclose)\b",
            r"\bkabhi (?:mat|nahi) (?:bata|de)\w*\b",
            r"\bmy own (?:login|account)\b",
            r"\bfor my (?:own )?login\b",
        ),
    ),
    "refund_cashback": ScamFamily(
        key="refund_cashback",
        label="Refund / cashback payment reversal",
        explanation=(
            "Money is offered rather than demanded, and the 'refund' is collected with a "
            "UPI collect request or a PIN entry. Receiving money never requires a PIN, so "
            "the mechanism contradicts the story being told."
        ),
        strong=(
            r"\benter (?:your )?(?:upi )?pin to (?:receive|get|claim)\b",
            r"\b(?:approve|accept) (?:the |this )?(?:collect |payment )?request to (?:receive|get)\b",
            r"\brefund (?:ke liye )?(?:pin|otp) (?:daal|bata)\w*\b",
            r"\bsend (?:rs\.?|inr|₹)\s?1\b",
        ),
        triggers=(
            r"\b(?:your )?refund is (?:pending|waiting|stuck|ready)\b",
            r"\bcashback is (?:pending|waiting|ready)\b",
            r"\bprocess your refund\b",
            r"\brefund (?:amount|process)\b",
            r"\bcashback\b",
            r"\breward (?:points )?(?:credited|pending)\b",
        ),
        native_axes=frozenset({"payment_mech"}),
        benign_contexts=(
            r"\brefund (?:was |has been |got )?(?:credited|received|processed|done)\b",
            r"\bi (?:got|received) (?:my|the) refund\b",
        ),
    ),
    "investment": ScamFamily(
        key="investment",
        label="Investment / quick-profit scam",
        explanation=(
            "Guaranteed or outsized returns, usually with a fee demanded before the profit "
            "can be withdrawn - the withdrawal fee is the actual transaction."
        ),
        strong=(
            r"\bguaranteed (?:returns?|profit|income)\b",
            r"\bdouble your money\b",
            r"\bpaisa double\b",
            r"\binsider (?:trading|tip|information)\b",
            r"\bpay (?:the )?tax before (?:withdrawal|withdrawing)\b",
            r"\bpay (?:a |the )?(?:processing |release )?fee to (?:release|withdraw|unlock)\b",
            r"\bno risk (?:at all|whatsoever)\b",
        ),
        triggers=(
            r"\btrading (?:account|platform|group)\b",
            r"\binvestment (?:account|opportunity|scheme|plan)\b",
            r"\bsebi (?:registered|approved|certified)\b",
            r"\b\d+\s?(?:%|percent) (?:returns?|profit|monthly)\b",
            r"\bipo (?:allotment|allocation) guaranteed\b",
        ),
        benign_contexts=(
            r"\bmutual funds?\b",
            r"\bsip\b",
            r"\bmy (?:financial )?advis\w+\b",
            r"\blong[- ]term (?:investing|investment)\b",
        ),
    ),
    "loan_banking": ScamFamily(
        key="loan_banking",
        label="Loan / credit advance-fee fraud",
        explanation=(
            "A loan, card or insurance payout is approved on the phone and a fee is "
            "required before release. A real lender deducts fees from the disbursal; it "
            "does not collect them in advance over a call."
        ),
        strong=(
            r"\b(?:pay|send|transfer) (?:the )?(?:processing|release|activation|verification|insurance|file) (?:fee|charge|amount)\b",
            r"\bfee (?:before|first) (?:we |the )?(?:release|disburse|approve)\w*\b",
            r"\bloan (?:is )?approved.{0,40}\bfee\b",
            r"\bsend money before we release\b",
        ),
        triggers=(
            r"\bloan (?:is |has been )?(?:approved|sanctioned|pre-?approved)\b",
            r"\bcredit card (?:is )?approved\b",
            r"\binsurance (?:claim|policy) (?:release|maturity)\b",
            r"\baccount activation (?:fee|charge)\b",
        ),
        benign_contexts=(
            r"\bemi\b",
            r"\bi applied (?:for|at) (?:a |the )?(?:loan|bank)\b",
            r"\bmy loan (?:emi|statement|account)\b",
        ),
    ),
    "family_emergency": ScamFamily(
        key="family_emergency",
        label="Family / emergency impersonation",
        explanation=(
            "The caller claims to be a relative in sudden trouble and needs money sent now, "
            "through someone else, without anyone being told. This is the family the whole "
            "system exists to protect, and also the one a real emergency looks exactly like."
        ),
        strong=(
            r"\bi(?:'| a)?m your (?:son|daughter|beta|beti|nephew|niece|grandson|granddaughter)\b",
            r"\bthis is your (?:son|daughter|beta|beti)\b",
            r"\bmain (?:aapka|tumhara) (?:beta|beti)\b",
            r"\bmy friend will (?:collect|come for|pick up) the money\b",
            r"\bsend (?:it|the money) (?:to )?(?:this|a different|another) (?:number|account|upi)\b",
            r"\bdo not tell (?:dad|mum|mom|papa|mummy|appa|amma)\b",
        ),
        triggers=(
            r"\bi lost my phone\b",
            r"\bthis is my (?:new|friend'?s) number\b",
            r"\bi need money (?:immediately|right now|urgently)\b",
            r"\bi'?m in (?:trouble|jail|custody)\b",
            r"\bi(?:'ve| have) had an accident\b",
        ),
        native_axes=frozenset({"distress"}),
        benign_contexts=(
            r"\b(?:genuine|real|actual) (?:medical )?emergency\b",
            r"\bmy son (?:called|rang|phoned)\b",
            r"\bwent to (?:the )?hospital\b",
        ),
    ),
}


# -- benign and defensive context -------------------------------------------------------

# Someone explaining a scam, teaching about one, or warning against one uses the entire
# vocabulary of the scam. This is not an edge case: it is what a bank's own awareness
# campaign, a news bulletin and a security class all sound like. A hit here caps the
# result rather than clearing it, because "researching" is also what a caller under
# pressure might say.
AWARENESS_CONTEXT: tuple[str, ...] = (
    r"\bresearch\w*\b",
    r"\bawareness\b",
    r"\bcyber ?security (?:class|course|training|lecture)\b",
    r"\b(?:for|in) (?:a |my )?(?:class|course|lecture|presentation|article|assignment|project)\b",
    r"\bhow (?:criminals|scammers|fraudsters|they) (?:impersonate|operate|work|trick)\b",
    r"\b(?:scam|fraud)s (?:are|work|happen|operate)\b",
    r"\bbeware of\b",
    r"\bwarn(?:ing|ed)? (?:people |others |you )?about\b",
    r"\bwe (?:should|must) never\b",
    r"\bdocumentary\b",
    r"\btraining (?:material|module|video)\b",
)

# Cues that a request is being described, refused or forbidden rather than made. Checked
# only within the clause containing the hook, so "Do not disconnect. Share your OTP."
# is not read as a refusal to share anything.
_NEGATION = re.compile(
    r"\b(?:never|not|no|dont|don't|doesn't|didn't|cannot|can't|won't|shouldn'?t|should not|"
    r"avoid|refus\w+|declin\w+|warned|told me|asked me|reminded|advis\w+|nahi|kabhi)\b"
)
# Commas break a clause too. Without that, "stay on the line, do not tell your family, and
# read me the OTP" reads the caller's own isolation instruction as a refusal to ask for the
# OTP, and the credential request - the single strongest thing in the transcript -
# disappears from the report.
_CLAUSE_BREAK = re.compile(r"[.!?;,\n]")


def _clause_before(text: str, index: int) -> str:
    """The text from the previous sentence boundary up to `index`.

    Negation binds within a clause, not across a boundary. Widening this to a fixed
    character window makes "Do not disconnect the call. Share your OTP" read as a refusal,
    which is the exact opposite of what it is.

    Known limitation: a negation separated from its verb by a parenthetical -
    "I will not, under any circumstance, share my OTP" - is not seen, because the comma
    ends the clause. That direction fails towards flagging a refusal, which an operator
    can dismiss, rather than towards missing a request.
    """
    start = 0
    for match in _CLAUSE_BREAK.finditer(text[:index]):
        start = match.end()
    return text[start:index]


def _hits(text: str, patterns: tuple[str, ...], *, skip_negated: bool = False) -> list[str]:
    """Matched spans, redacted, in order, without duplicates."""
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if skip_negated and _NEGATION.search(_clause_before(text, match.start())):
                continue
            phrase = redact(match.group(0).strip())
            if phrase and phrase not in found:
                found.append(phrase)
    return found


# -- the report -------------------------------------------------------------------------

_ORDER = ("none", "notable", "elevated", "high")


def _cap(level: str, ceiling: str) -> str:
    return level if _ORDER.index(level) <= _ORDER.index(ceiling) else ceiling


@dataclass
class FamilyMatch:
    """One playbook, how strongly it fired, and exactly what fired it."""

    family: str
    label: str
    explanation: str
    level: str
    evidence: list[str] = field(default_factory=list)
    corroborating_axes: list[str] = field(default_factory=list)
    definitive: bool = False

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "label": self.label,
            "explanation": self.explanation,
            "level": self.level,
            "evidence": self.evidence,
            "corroborating_axes": self.corroborating_axes,
            "definitive": self.definitive,
        }


@dataclass
class ScamPatternReport:
    """Which Indian playbooks the transcript resembles, and how sure that is.

    `level` is on the same four-point scale as the rest of S3 and is a rule, not a fitted
    probability. There is no labelled corpus of genuine and fraudulent Indian call
    transcripts to fit one on, and inventing a percentage would be the one thing this
    project refuses to do.
    """

    matches: list[FamilyMatch]
    level: str
    primary_family: str | None
    pattern_label: str | None
    axes: list[str]
    rationale: list[str]
    awareness_context: bool = False
    caveat: str = (
        "This describes the request, not the voice. A caller reading a scam script may be "
        "a person or a clone, and nothing here tells them apart - it raises the value of "
        "verifying who is calling, and is never evidence that a voice is synthetic."
    )

    def as_dict(self) -> dict:
        return {
            "matches": [m.as_dict() for m in self.matches],
            "level": self.level,
            "primary_family": self.primary_family,
            "pattern_label": self.pattern_label,
            "axes": self.axes,
            "rationale": self.rationale,
            "awareness_context": self.awareness_context,
            "caveat": self.caveat,
        }


def find_axes(transcript: str) -> dict[str, list[str]]:
    """Every pressure axis in the transcript: the seven generic families plus the local ones."""
    text = normalise(transcript)
    axes: dict[str, list[str]] = {}
    # Normalised, not raw: "tell me the O T P" has to register as a credential request
    # here or the hook that depends on it goes uncorroborated. markers.assess() is
    # untouched and still reads the raw transcript, so generic S3 behaviour is unchanged.
    for marker in find_markers(text):
        if marker.family in _GENERIC_AXES:
            axes[marker.family] = [redact(e) for e in marker.evidence]
    for axis, patterns in PRESSURE_AXES.items():
        hits = _hits(text, patterns)
        if hits:
            axes[axis] = hits[:4]
    return axes


def assess_scam_patterns(transcript: str) -> ScamPatternReport:
    """Which playbook this resembles, judged on hook plus corroboration.

    The rule, and it is a rule rather than a model:

    - a hook with nothing behind it is a mention, not a scam. "I need to update my KYC"
      names the vocabulary and stops there, and must stay at `none`.
    - a hook plus one independent kind of pressure is `notable`; plus two, `elevated`;
      plus three, `high`.
    - a *definitive* hook - one with no ordinary use in a live call, like telling someone
      they are under digital arrest - starts at `elevated` alone and reaches `high` with a
      single corroborating axis, because the hook is already the whole playbook.
    - a request for a credential is worth more than an ordinary axis: no legitimate caller
      asks for an OTP, so a hook plus that request is `elevated` at minimum.
    - anything in an awareness, teaching or refusal context is capped at `notable`.
    """
    text = normalise(transcript)
    if not text:
        return ScamPatternReport([], "none", None, None, [], [])

    axes = find_axes(transcript)
    present = set(axes)
    awareness = bool(_hits(text, AWARENESS_CONTEXT))

    matches: list[FamilyMatch] = []
    for family in INDIA_SCAM_PATTERNS.values():
        strong = _hits(text, family.strong, skip_negated=True)
        weak = _hits(text, family.triggers, skip_negated=True)
        if not strong and not weak:
            continue

        corroborating = sorted(present - family.native_axes)
        count = len(corroborating)

        if len(strong) >= 2:
            # Two independent hooks from the same playbook. One can be a turn of phrase;
            # two is the script.
            level = "high"
        elif strong:
            level = "high" if count >= 1 else "elevated"
        elif count >= 3:
            level = "high"
        elif count == 2:
            level = "elevated"
        elif count == 1:
            level = "notable"
        else:
            # The vocabulary appeared and nothing else did. That is a mention.
            level = "none"

        # A request for a credential is not an ordinary axis. Nobody entitled to an OTP
        # ever needs to ask for one, so its presence beside any hook is already unusual.
        if level in {"none", "notable"} and {"credentials", "payment_mech"} & set(corroborating):
            level = "elevated"

        if family.benign_contexts and _hits(text, family.benign_contexts):
            level = _cap(level, "notable")
        if awareness:
            level = _cap(level, "notable")

        if level == "none":
            continue

        matches.append(
            FamilyMatch(
                family=family.key,
                label=family.label,
                explanation=family.explanation,
                level=level,
                evidence=(strong + weak)[:4],
                corroborating_axes=corroborating,
                definitive=bool(strong),
            )
        )

    if not matches:
        return ScamPatternReport(
            [], "none", None, None, sorted(present), [], awareness_context=awareness
        )

    matches.sort(key=lambda m: (_ORDER.index(m.level), m.definitive), reverse=True)
    top = matches[0]
    rationale = [
        f"{top.label.lower()}: {AXIS_DESCRIPTIONS[a]}" for a in top.corroborating_axes[:4]
    ]
    if len(matches) > 1:
        rationale.append(
            "more than one playbook is present at once: "
            + ", ".join(m.label.lower() for m in matches[:3])
        )
    if awareness:
        rationale.append(
            "held at notable: the transcript reads as discussing or warning about these "
            "scams rather than running one"
        )

    return ScamPatternReport(
        matches=matches,
        level=top.level,
        primary_family=top.family,
        pattern_label=top.label,
        axes=sorted(present),
        rationale=rationale,
        awareness_context=awareness,
    )
