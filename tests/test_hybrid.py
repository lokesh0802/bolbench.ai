from bolbench.hybrid import canonical
from bolbench.number_packs import choose_packs, normalize_numbers


def test_number_representation_and_unicode():
    rules = {"दस": "10"}
    assert canonical("दस!", rules) == canonical("१०", rules) == "10"
    assert canonical("10.5", rules) != canonical("105", rules)
    assert canonical("1,000", rules) == "1000"


def test_rules_match_whole_words():
    assert canonical("दसवां दस", {"दस": "10"}) == "दसवां 10"


def test_language_overrides_region():
    config = {'always_available': ['en'], 'regions': {'south': {'packs': ['ta', 'te']}}}
    packs, source = choose_packs({'language': 'telugu', 'region': 'south'}, config)
    assert packs == ['en', 'te']
    assert source == 'language'


def test_compounds_and_articles_are_flagged():
    text, flags, found = normalize_numbers('two hundred', {'two': '2', 'hundred': '100'})
    assert text == 'two hundred' and flags and found
    assert normalize_numbers('एक घर', {'एक': '1'})[1]
    assert normalize_numbers('दस किलोमीटर', {'दस': '10'})[0] == '10 किलोमीटर'
