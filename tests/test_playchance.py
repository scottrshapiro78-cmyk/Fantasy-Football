from ffmodel.playchance import _parse_news


def test_body_part_from_news_blurb_not_head_coach():
    n = "Questionable, est. return Dec 6 (Head coach Mike LaFleur said Monday that Beck (back) will start (ESPN))"
    assert _parse_news(n) == ("Questionable", "none", "back")


def test_official_report_note():
    assert _parse_news("Questionable, est. return Dec 6 (ankle, official report, limited last practice)") == ("Questionable", "Lim", "ankle")
    assert _parse_news("Questionable, est. return Dec 6 (concussion, official report, DNP last practice)") == ("Questionable", "DNP", "head")


def test_vague_note():
    assert _parse_news("Questionable, est. return Dec 6 (questionable (ESPN))") == ("Questionable", "none", "other")
