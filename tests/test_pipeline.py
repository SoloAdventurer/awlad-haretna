from awlad_haretna.chat import ChatEngine
from awlad_haretna.config import path_for
from awlad_haretna.data.chunk import Chunk, chunk_text
from awlad_haretna.data.normalize import arabic_ratio, clean, for_index, western_digits
from awlad_haretna.llm import EchoLLM
from awlad_haretna.persona import list_personas, system_prompt
from awlad_haretna.retrieval.index import AuthorIndex


def test_normalize():
    assert clean("الـــحارة   القديمة") == "الحارة القديمة"
    assert for_index("إِنَّ الأَدَبَ") == "ان الادب"
    assert for_index("مستشفى") == "مستشفي"
    assert western_digits("١٩٨٨") == "1988"
    assert arabic_ratio("نجيب محفوظ") == 1.0
    assert arabic_ratio("hello") == 0.0


def test_chunking_overlap_and_size():
    text = "\n".join(" ".join(["كلمة"] * 100) for _ in range(10))  # 1000 words
    chunks = chunk_text(text, target_words=300, overlap_words=50, min_words=40)
    assert len(chunks) >= 3
    assert all(len(c.split()) <= 360 for c in chunks)


def test_personas_load_and_prompt():
    personas = list_personas(path_for("personas"))
    assert {"mahfouz", "taha_hussein", "hakim"} <= set(personas)
    sp = system_prompt(personas["mahfouz"])
    assert "نجيب محفوظ" in sp and "2006" in sp


def _toy_index():
    chunks = [
        Chunk("a", "mahfouz", "b1", "الحرافيش", "عاشور الناجي كان فتوة عادلًا يحمي الحرافيش في الحارة."),
        Chunk("b", "mahfouz", "b2", "بين القصرين", "السيد أحمد عبد الجواد يجلس في دكانه بالنحاسين."),
        Chunk("c", "mahfouz", "b3", "اللص والكلاب", "خرج سعيد مهران من السجن يبحث عن الانتقام."),
    ]
    return AuthorIndex.build(chunks, {"backend": "tfidf"})


def test_tfidf_retrieval():
    hits = _toy_index().search("من هو عاشور الناجي؟", k=1)
    assert hits[0].chunk.id == "a"


def test_chat_engine_offline(tmp_path):
    idx = _toy_index()
    idx.save(tmp_path / "idx")
    idx = AuthorIndex.load(tmp_path / "idx", {"backend": "tfidf"})
    persona = list_personas(path_for("personas"))["mahfouz"]
    eng = ChatEngine(persona, idx, EchoLLM(), top_k=2)
    turn = eng.ask("حدثني عن سعيد مهران")
    assert turn.hits[0].chunk.id == "c"
    msgs = eng.build_messages("سؤال", turn.hits)
    assert "اللص والكلاب" in msgs[0]["content"]
