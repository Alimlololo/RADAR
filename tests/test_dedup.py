import random
import time

from sqlalchemy import select

from radar.db import Message
from radar.ingest.csv_importer import import_csv
from radar.nlp.dedup import assign_clusters, cluster_texts, jaccard, shingles
from tests.conftest import DEMO_CSV

BASE = "Нужна карта для переводов, оплата 50 000 тг в день, пиши в Telegram <HANDLE_aaaaaaaa>"


def test_shingles_and_jaccard():
    assert shingles("абвгдеж", 5) == {"абвгд", "бвгде", "вгдеж"}
    assert shingles("ab", 5) == {"ab"}  # shorter than one shingle
    assert jaccard(shingles("абвгдеж", 5), shingles("абвгдеж", 5)) == 1.0
    assert jaccard(shingles("абвгдеж", 5), shingles("зийклмн", 5)) == 0.0


def test_exact_duplicates_share_a_cluster():
    assert cluster_texts([BASE, "Совсем другой пост про вакансию курьера", BASE]) == [0, 1, 0]


def test_copy_with_other_contact_and_amount_is_near_duplicate():
    other = BASE.replace("aaaaaaaa", "bbbbbbbb").replace("50 000", "60 000")
    assert cluster_texts([BASE, other])[1] == 0


def test_lookalike_letters_do_not_hide_a_copy():
    disguised = BASE.replace("карта", "кapтa").replace("оплата", "оплaтa")
    assert cluster_texts([BASE, disguised])[1] == 0


def test_kazakh_copy_with_small_edit():
    a = "Үйден жұмыс! Картаңыз керек, күніне 30 000 тг табыс. Тек Telegram арқылы жазыңыз"
    b = "Үйден жұмыс! Картаңыз керек, күніне 40 000 тг табыс. Тек Telegram арқылы жазыңыз!"
    assert cluster_texts([a, b])[1] == 0


def test_different_posts_are_separate():
    texts = [BASE,
             "Требуется курьер на Kaspi Магазин, график 5/2, официальное трудоустройство",
             "Завтра в 18:00 встреча выпускников в школе, приходите все"]
    assert cluster_texts(texts) == [0, 1, 2]


def test_chain_links_into_one_cluster():
    a = "x" * 10 + "abcdefghij" * 3
    b = "x" * 10 + "abcdefghij" * 3 + "klmnop"
    c = "x" * 10 + "abcdefghij" * 3 + "klmnop" + "qrstuv"
    clusters = cluster_texts([a, b, c], threshold=0.7)
    assert clusters[0] == clusters[1] == clusters[2]


def test_assign_clusters_writes_ids_to_db(session, anonymizer):
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    summary = assign_clusters(session)
    ids = session.scalars(select(Message.duplicate_cluster_id)).all()
    assert None not in ids
    assert summary["messages"] == 20
    assert summary["clusters"] == len(set(ids))


def test_5000_texts_are_fast_enough():
    """Pure-Python Jaccard (no MinHash) must stay under a few seconds for 5000 posts."""
    rng = random.Random(1)
    alphabet = "абвгдежзиклмнопрстуфхцчшэюя"
    # 20 000 invented words of 4-9 letters: about as varied as real Russian text
    words = ["".join(rng.choices(alphabet, k=rng.randint(4, 9))) for _ in range(20000)]
    texts = [" ".join(rng.choices(words, k=25)) for _ in range(4800)]
    texts += [texts[i] + " добавка" for i in range(200)]  # 200 planted near-duplicates
    start = time.perf_counter()
    clusters = cluster_texts(texts)
    seconds = time.perf_counter() - start
    assert len(set(clusters)) == 4800
    assert seconds < 20, f"too slow: {seconds:.1f}s, switch to MinHash"
    print(f"5000 texts clustered in {seconds:.1f}s")
