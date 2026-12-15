"""Spoken-form helper: numbers to Burmese words, respellings, Latin hints."""
import re

DIGITS = "၀၁၂၃၄၅၆၇၈၉"
ONES = ["သုည","တစ်","နှစ်","သုံး","လေး","ငါး","ခြောက်","ခုနစ်","ရှစ်","ကိုး"]
UNITS = [(10**7,"ကုဋေ"),(10**6,"ဆယ်သိန်း"),(10**5,"သိန်း"),(10**4,"သောင်း"),(10**3,"ထောင်"),(100,"ရာ"),(10,"ဆယ်")]

def num_to_burmese(n:int)->str:
    if n==0: return ONES[0]
    if n<10: return ONES[n]
    if n==10: return "တစ်ဆယ်"
    parts=[]
    for val,name in UNITS:
        if n>=val:
            q,r=divmod(n,val)
            if val==10:
                parts.append(ONES[q]+"ဆယ်" if q>1 else "တစ်ဆယ်")
            elif q==1:
                parts.append("တစ်"+name)
            else:
                parts.append(num_to_burmese(q)+name)
            n=r
    if n: parts.append(ONES[n])
    # join with connective where natural (simple concatenation reads fine for TTS)
    return "".join(parts)

def _norm_digits(s:str)->str:
    return "".join(str(DIGITS.index(c)) if c in DIGITS else c for c in s)

def numbers_to_words(text:str)->str:
    def repl(m):
        raw=m.group(0).replace(",","")
        try: return num_to_burmese(int(_norm_digits(raw)))
        except ValueError: return m.group(0)
    return re.sub(r"[0-9၀-၉][0-9၀-၉,]*", repl, text)

RESPELL = {"ကျွန်မ":"ကျမ","ကျွန်တော်":"ကျနော်","သူငယ်ချင်း":"သယ်ငယ်ချင်း",
           "ညီမလေး":"ညီမှလေး","ဒဿဂိရိ":"ဒတ်သဂိရိ","ဒဿရထ":"ဒတ်သရထ",
           "အမေ":"အမေး"}
LATIN_HINT = {"video":"ဗီဒီယို","clone":"ကလုန်း","app":"အက်ပ်","online":"အွန်လိုင်း","offline":"အော့ဖ်လိုင်း","like":"လိုက်","share":"ရှဲ","follow":"ဖော်လို",
              "comment":"ကွန်မန့်","live":"လိုက်(ဗ်)","online":"အွန်လိုင်း"}

def spoken_form(text:str, respell:bool=True, numbers:bool=True, latin:bool=True)->str:
    out=text
    if numbers: out=numbers_to_words(out)
    if respell:
        for k,v in RESPELL.items(): out=out.replace(k,v)
    if latin:
        for k,v in LATIN_HINT.items():
            out=re.sub(rf"\b{k}\b", v, out, flags=re.I)
    return out

def chunk_text(text:str, limit:int=280):
    parts=[p.strip() for p in re.split(r"(?<=[။.!?\n])\s*", text) if p.strip()]
    chunks=[]; cur=""
    for p in parts:
        while len(p)>limit:
            cut=p.rfind(" ",0,limit); cut=cut if cut>0 else limit
            if cur: chunks.append(cur); cur=""
            chunks.append(p[:cut].strip()); p=p[cut:].strip()
        if cur and len(cur)+1+len(p)>limit: chunks.append(cur); cur=p
        else: cur=f"{cur} {p}".strip()
    if cur: chunks.append(cur)
    return chunks
