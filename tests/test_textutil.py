import sys; sys.path.insert(0, ".")
from app.textutil import num_to_burmese, spoken_form, chunk_text
def test_numbers():
    assert num_to_burmese(10000) == "တစ်သောင်း"
    assert num_to_burmese(40) == "လေးဆယ်�"
    assert spoken_form("ကျွန်မ ၁၀,၀၀၀ video") == "ကျမ တစ်သောင်း ဗီဒီယို"
def test_chunks():
    assert len(chunk_text("စာသား။ "*200)) > 1
