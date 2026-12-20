from CellM2D import CellM2D, DomainCall, MotifWalk


def test_public_api_imports():
    assert callable(CellM2D)
    assert callable(MotifWalk)
    assert callable(DomainCall)
