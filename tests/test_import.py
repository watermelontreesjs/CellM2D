from cellmotif2domain import Cellmotif2domain, DomainCall, MotifWalk


def test_public_api_imports():
    assert Cellmotif2domain is not None
    assert MotifWalk is not None
    assert DomainCall is not None
