from scripts.build_coling_multitoken_manifest import PHRASE_PROFILES


def test_mistral_lexical_profiles_have_disjoint_candidate_words() -> None:
    first = PHRASE_PROFILES["mistral_v03"]
    second = PHRASE_PROFILES["mistral_v03_lexical_b"]

    assert set(first) == set(second)
    assert len(set(first.values())) == 8
    assert len(set(second.values())) == 8

    first_words = {word for phrase in first.values() for word in phrase.split()}
    second_words = {word for phrase in second.values() for word in phrase.split()}
    assert first_words.isdisjoint(second_words)
    assert all(len(phrase.split()) == 2 for phrase in second.values())
    assert len(second_words) == 16
